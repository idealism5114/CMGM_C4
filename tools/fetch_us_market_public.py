"""Snapshot public US market inputs separately from the domestic dataset."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import hashlib
from http.client import HTTPException
from io import StringIO
import json
from pathlib import Path
import re
import shutil
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parents[1] / 'datasets/us_market/raw'
FED_CURVES = 'https://www.federalreserve.gov/data/yield-curve-tables/'
MEMBERS = 'https://raw.githubusercontent.com/fja05680/sp500/a2430f2/'
OSBAP = 'https://github.com/Alexander-M-Dickerson/osbap-site/releases/download/data-2026/'
FINSABER = 'https://huggingface.co/datasets/finsaber-team/FINSABER-V2-Data/resolve/main/'
FUTURES_ARCHIVE = 'https://www.turtletrader.com/cddata/'
SUPPLEMENT = {
    **{f'stocks/finsaber/price_daily/year={year}/part-000.parquet':
       FINSABER + f'price_daily/year%3D{year}/part-000.parquet' for year in range(2000, 2026)},
    'stocks/sp500_25_years_kaggle.zip':
        'https://www.kaggle.com/api/v1/datasets/download/darkmatternet/s-and-p-500-stocks-25-years-of-data-updated-daily',
    'futures/archive_GF_feeder_cattle.zip': FUTURES_ARCHIVE + 'fc.zip',
    'futures/archive_HE_hogs.zip': FUTURES_ARCHIVE + 'lh.zip',
    'futures/archive_ZO_oats.zip': FUTURES_ARCHIVE + 'o.zip',
}
SOURCES = {
    'stocks/sp500_membership_community.csv': MEMBERS + 'S%26P%20500%20Historical%20Components%20%26%20Changes.csv',
    'stocks/sp500_membership_community_updated.csv': MEMBERS + 'S%26P%20500%20Historical%20Components%20%26%20Changes%20%28Updated%29.csv',
    'stocks/sp500_membership_LICENSE': MEMBERS + 'LICENSE',
    'bonds/fed_nominal_curve.csv': FED_CURVES + 'feds200628.csv',
    'bonds/fed_tips_curve.csv': FED_CURVES + 'feds200805.csv',
    'bonds/treasury_bill_rates_2002_2024.csv': 'https://home.treasury.gov/system/files/276/bill-rates-2002-2024.csv',
    'futures/eia_petroleum_nearby.xls': 'https://www.eia.gov/dnav/pet/xls/PET_PRI_FUT_S1_D.xls',
    'futures/eia_natural_gas_nearby.xls': 'https://www.eia.gov/dnav/ng/xls/NG_PRI_FUT_S1_D.xls',
    'exploratory/futures_front_month_ohlcv.csv': 'https://dataset.aethereal.top/files/commodity-prices.csv',
    'exploratory/sp500_stock_prices.zip': 'https://www.kaggle.com/api/v1/datasets/download/andrewmvd/sp-500-stocks?datasetVersionNumber=1023',
    'bonds/stage1_daily_panel_2026_2002_2016.parquet': OSBAP + 'stage1_daily_panel_2026_2002_2016.parquet',
    'bonds/stage1_daily_panel_2026_2017_2025.parquet': OSBAP + 'stage1_daily_panel_2026_2017_2025.parquet',
}


def inspect_content(name, path):
    if name.endswith('.parquet'):
        with path.open('rb') as handle:
            if handle.read(4) != b'PAR1':
                raise ValueError('response lacks the Parquet file header')
            handle.seek(-4, 2)
            if handle.read(4) != b'PAR1':
                raise ValueError('incomplete Parquet file')
        return {}
    if name.endswith('.zip'):
        with ZipFile(path) as archive:
            if 'stock' in path.name and not any(n.lower().endswith('sp500_stocks.csv') for n in archive.namelist()):
                raise ValueError('stock price CSV missing from archive')
            if not any(member.file_size > 0 for member in archive.infolist()):
                raise ValueError('empty data archive')
        return {}
    payload = path.read_bytes()
    if name.endswith('.xls'):
        if not payload.startswith(bytes.fromhex('d0cf11e0a1b11ae1')):
            raise ValueError('response lacks the XLS file signature')
        return {}
    content = payload.decode('utf-8-sig')
    if name.endswith('LICENSE'):
        if 'MIT License' not in content:
            raise ValueError('expected the upstream MIT license')
        return {}
    dates = []
    for row in csv.reader(StringIO(content)):
        if len(row) < 2 or not any(value.strip() not in ('', '.', 'NA') for value in row[1:]):
            continue
        date = row[0]
        if re.fullmatch(r'\d{1,2}/\d{1,2}/\d{2}', date):
            date = datetime.strptime(date, '%m/%d/%y').date().isoformat()
        if re.fullmatch(r'\d{4}-\d{2}-\d{2}', date):
            dates.append(date)
    if len(dates) < 100:
        raise ValueError('expected a historical CSV with ISO date rows')
    return dict(dated_rows=len(dates), start=min(dates), end=max(dates))


def fetch(folder, entry):
    name, url = entry
    path = folder / name
    try:
        state = 'existing' if path.is_file() else 'downloaded'
        staging = path
        if state == 'downloaded':
            path.parent.mkdir(parents=True, exist_ok=True)
            staging = path.with_name(path.name + '.partial')
            request = Request(url, headers={'User-Agent': 'ST-Research-Data/1.0'})
            with urlopen(request, timeout=60) as response, staging.open('wb') as output:
                shutil.copyfileobj(response, output)
                expected = response.headers.get('Content-Length')
                if expected is not None and output.tell() != int(expected):
                    raise ValueError('download size differs from Content-Length')
        stats = inspect_content(name, staging)
        digest = hashlib.sha256()
        with staging.open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(block)
        if state == 'downloaded':
            staging.replace(path)
        record = dict(status=state, bytes=path.stat().st_size, sha256=digest.hexdigest(), **stats)
    except (OSError, ValueError, HTTPException, BadZipFile) as error:
        record = dict(status='failed', error=str(error))
    return dict(path=name, url=url, **record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', default='public_v1')
    parser.add_argument('--include-bond-panel', action='store_true', help='download approximately 2 GB of daily company bond data')
    parser.add_argument('--supplement', action='store_true', help='download the supplementary stock and futures sources')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*', args.snapshot):
        parser.error('snapshot must be a directory name using letters, numbers, hyphens or underscores')
    folder = ROOT / args.snapshot
    folder.mkdir(parents=True, exist_ok=True)
    sources = SUPPLEMENT if args.supplement else {
        name: url for name, url in SOURCES.items()
        if args.include_bond_panel or not name.endswith('.parquet')
    }
    with ThreadPoolExecutor(max_workers=4) as workers:
        records = list(workers.map(lambda entry: fetch(folder, entry), sources.items()))
    manifest = folder / 'manifest.json'
    previous = json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else []
    merged = {record['path']: record for record in previous}
    merged.update((record['path'], record) for record in records)
    staging = manifest.with_suffix('.tmp')
    staging.write_text(json.dumps(list(merged.values()), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    staging.replace(manifest)
    for result in records:
        print(f"{result['status']:<10} {result['path']} {result.get('error', '')}")
    print(manifest)
    return int(any(result['status'] == 'failed' for result in records))


if __name__ == '__main__':
    raise SystemExit(main())
