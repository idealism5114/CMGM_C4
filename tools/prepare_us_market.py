"""Build aligned US price features and EIA futures targets from the local snapshot."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1] / 'datasets/us_market'
PREPARED = ROOT / 'processed/v2'
REFERENCE_CALENDAR = 'XNYS'
HORIZONS = (1, 5, 10, 20)
EIA_SHEETS = {
    'CL': ('petroleum', 'Data 1'),
    'NG': ('natural_gas', 'Data 2'),
    'RB': ('petroleum', 'Data 3'),
    'HO': ('petroleum', 'Data 4'),
}
ARCHIVES = {'GF': 'FC', 'HE': 'LH', 'ZO': 'O'}


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def write_query(db, query, path):
    db.execute(f'COPY ({query}) TO {literal(path)} (FORMAT PARQUET, COMPRESSION ZSTD)')


def parquet(path):
    return f'read_parquet({literal(path)}, hive_partitioning=false)'


def price_features(query, keys):
    """Use exact session offsets. A null input never becomes a flat return."""
    window = f'PARTITION BY {keys} ORDER BY session_id'
    returns = ', '.join(
        f'CASE WHEN session_id - lag(session_id, {n}) OVER series = {n} '
        f'THEN price / nullif(lag(price, {n}) OVER series, 0) - 1 END AS return_{n}'
        for n in HORIZONS
    )
    rolling = []
    for n in (5, 20):
        frame = f'({window} ROWS BETWEEN {n - 1} PRECEDING AND CURRENT ROW)'
        rolling += [
            f'CASE WHEN count(return_1) OVER {frame} = {n} '
            f'THEN stddev_samp(return_1) OVER {frame} END AS volatility_{n}',
            f'CASE WHEN count(price) OVER {frame} = {n} '
            f'AND session_id - lag(session_id, {n - 1}) OVER series = {n - 1} '
            f'THEN price / nullif(avg(price) OVER {frame}, 0) - 1 END AS distance_ma_{n}',
        ]
    return f"""
        WITH observed AS ({query}),
        changes AS (
            SELECT *, {returns}
            FROM observed WINDOW series AS ({window})
        )
        SELECT *, price IS NOT NULL AS price_observed, {', '.join(rolling)}
        FROM changes WINDOW series AS ({window})
    """


def calendar_hash(dates):
    labels = dates.to_numpy(dtype='datetime64[D]').astype(str)
    return hashlib.sha256(('\n'.join(labels) + '\n').encode()).hexdigest()


def create_calendar(db, raw):
    import exchange_calendars

    source = parquet(raw / 'stocks/finsaber/price_daily/year=*/part-000.parquet')
    start, end = db.execute(f'SELECT min(date), max(date) FROM {source}').fetchone()
    exchange = exchange_calendars.get_calendar(REFERENCE_CALENDAR, start=start, end=end)
    dates = exchange.sessions
    # The pinned calendar release predates NYSE's Carter mourning closure.
    extra_closures = pd.DatetimeIndex(['2025-01-09'])
    dates = dates.difference(extra_closures)
    db.register('reference_sessions', pd.DataFrame({'date': dates, 'session_id': np.arange(len(dates))}))
    db.execute('CREATE TABLE calendar AS SELECT CAST(date AS DATE) AS date, '
               'CAST(session_id AS INTEGER) AS session_id FROM reference_sessions ORDER BY session_id')
    db.unregister('reference_sessions')
    return dates, {
        'exchange': REFERENCE_CALENDAR, 'exchange_calendars': exchange_calendars.__version__,
        'additional_closures': extra_closures.strftime('%Y-%m-%d').tolist(),
        'sessions_sha256': calendar_hash(dates),
    }


def prepare_equities(db, raw, out):
    source = parquet(raw / 'stocks/finsaber/price_daily/year=*/part-000.parquet')
    query = f"""
        SELECT calendar.date, calendar.session_id, upper(trim(symbol)) AS ticker,
            cik, concat(upper(trim(symbol)), ':', cik) AS asset_id,
            CASE WHEN isfinite(adjusted_close) AND adjusted_close > 0
                THEN adjusted_close END AS price,
            CASE WHEN volume >= 0 THEN volume END AS volume,
            CASE WHEN least(open, close, low) > 0
                 AND greatest(open, close) <= high AND least(open, close) >= low
                 AND isfinite(high) AND isfinite(low) THEN high / low - 1 END AS intraday_range,
            CASE WHEN least(open, close, low) > 0
                 AND greatest(open, close) <= high AND least(open, close) >= low
                 AND isfinite(open) AND isfinite(close) THEN close / open - 1 END AS intraday_return
        FROM {source} JOIN calendar USING (date) WHERE symbol IS NOT NULL
    """
    path = out / 'equities.parquet'
    write_query(db, price_features(query, 'asset_id'), path)
    members = raw / 'stocks/sp500_membership_community_updated.csv'
    db.execute(f"""
        CREATE TEMP TABLE membership_spells AS
        SELECT date AS started, lead(date) OVER (ORDER BY date) AS ended, tickers
        FROM read_csv_auto({literal(members)})
    """)
    write_query(db, f"""
        WITH membership AS (
            SELECT c.date, c.session_id, upper(trim(unnest(string_split(m.tickers, ',')))) AS ticker
            FROM calendar c JOIN membership_spells m ON c.date >= m.started
                AND (m.ended IS NULL OR c.date < m.ended)
        )
        SELECT m.date, m.session_id, m.ticker, e.* EXCLUDE (date, session_id, ticker, price_observed),
               coalesce(e.price_observed, false) AS price_observed
        FROM (SELECT DISTINCT * FROM membership) m
        LEFT JOIN {parquet(path)} e USING (date, session_id, ticker)
        ORDER BY m.date, m.ticker
    """, out / 'sp500_members_aligned.parquet')


def prepare_bonds(db, raw, out):
    source = parquet(raw / 'bonds/stage1_daily_panel_*.parquet')
    query = f"""
        WITH quoted_dates AS (
            SELECT DISTINCT cast(trd_exctn_dt AS DATE) AS observed_date FROM {source}
        ), date_map AS (
            SELECT observed_date, c.date, c.session_id
            FROM quoted_dates ASOF JOIN calendar c ON observed_date < c.date
        ), quotes AS (
            SELECT m.date, m.session_id, m.observed_date,
                trim(cusip_id) AS cusip, bond_maturity AS maturity_years, mod_dur AS duration,
                CASE WHEN prfull > 0 AND isfinite(prfull) THEN prfull END AS price,
                CASE WHEN isfinite(ytm) THEN ytm END AS yield_to_maturity,
                CASE WHEN isfinite(credit_spread) THEN credit_spread END AS credit_spread,
                CASE WHEN trade_count >= 0 THEN trade_count END AS trade_count,
                CASE WHEN dvolume >= 0 AND isfinite(dvolume) THEN dvolume END AS dollar_volume
            FROM {source} b JOIN date_map m ON cast(b.trd_exctn_dt AS DATE) = m.observed_date
            WHERE nullif(trim(cusip_id), '') IS NOT NULL
        ), unique_quotes AS (
            SELECT * FROM quotes QUALIFY count(*) OVER (PARTITION BY cusip, observed_date) = 1
        )
        SELECT * FROM unique_quotes
        QUALIFY row_number() OVER (PARTITION BY cusip, session_id ORDER BY observed_date DESC) = 1
    """
    path = out / 'corporate_bonds.parquet'
    write_query(db, price_features(query, 'cusip'), path)
    write_query(db, f"""
        WITH bucketed AS (
            SELECT *, CASE WHEN maturity_years < 3 THEN 'under_3y'
                           WHEN maturity_years < 5 THEN '3_to_5y'
                           WHEN maturity_years < 7 THEN '5_to_7y'
                           WHEN maturity_years < 10 THEN '7_to_10y'
                           WHEN maturity_years < 20 THEN '10_to_20y'
                           WHEN maturity_years >= 20 THEN '20y_plus' END AS maturity_bucket
            FROM {parquet(path)}
        ), portfolio AS (
            SELECT date, session_id, maturity_bucket, count(price) AS n_prices,
                   count(return_1) AS n_returns, avg(return_1) AS return_1,
                   avg(yield_to_maturity) AS yield_to_maturity, avg(credit_spread) AS credit_spread,
                   avg(duration) AS duration
            FROM bucketed WHERE maturity_bucket IS NOT NULL
            GROUP BY date, session_id, maturity_bucket
        ), aligned AS (
            SELECT c.date, c.session_id, b.maturity_bucket, coalesce(p.n_prices, 0) AS n_prices,
                   coalesce(p.n_returns, 0) AS n_returns, p.return_1, p.yield_to_maturity,
                   p.credit_spread, p.duration
            FROM calendar c CROSS JOIN (SELECT DISTINCT maturity_bucket FROM portfolio) b
            LEFT JOIN portfolio p USING (date, session_id, maturity_bucket)
        )
        SELECT *, {rolling_returns('maturity_bucket')} FROM aligned
        ORDER BY date, maturity_bucket
    """, out / 'corporate_bond_buckets_aligned.parquet')


def rolling_returns(key):
    fields = []
    for n in HORIZONS[1:]:
        w = f'(PARTITION BY {key} ORDER BY session_id ROWS BETWEEN {n - 1} PRECEDING AND CURRENT ROW)'
        fields.append(f'CASE WHEN count(return_1) OVER {w} = {n} AND min(return_1) OVER {w} > -1 '
                      f'THEN exp(sum(ln(CASE WHEN return_1 > -1 THEN 1 + return_1 END)) OVER {w}) - 1 END AS return_{n}')
    return ', '.join(fields)


def read_curve(path, prefix):
    with path.open(encoding='utf-8-sig') as handle:
        skip = next(i for i, line in enumerate(handle) if line.startswith('Date,'))
    frame = pd.read_csv(path, skiprows=skip, parse_dates=['Date'])
    return frame.set_index('Date').filter(regex=rf'^{prefix}[0-9]{{2}}$').apply(pd.to_numeric, errors='coerce')


def prepare_rates(db, raw, out, dates):
    bonds = raw / 'bonds'
    bills = pd.read_csv(bonds / 'treasury_bill_rates_2002_2024.csv')
    bills['Date'] = pd.to_datetime(bills['Date'], format='%m/%d/%y')
    bills = bills.set_index('Date').filter(like='COUPON EQUIVALENT').apply(pd.to_numeric, errors='coerce')
    curves = {
        'nominal_zero': read_curve(bonds / 'fed_nominal_curve.csv', 'SVENY'),
        'tips_zero': read_curve(bonds / 'fed_tips_curve.csv', 'TIPSY'),
        'treasury_bill': bills,
    }
    frames = []
    for source, frame in curves.items():
        aligned = frame.reindex(dates)
        for series in aligned:
            observed = aligned[series]
            level = observed.ffill(limit=2)
            tenor = float(series.split()[0]) / 52 if source == 'treasury_bill' else int(series[-2:])
            # Only the continuously compounded zero curves convert to zero-coupon prices.
            price = np.exp(-tenor * observed / 100) if source != 'treasury_bill' else np.nan
            frames.append(pd.DataFrame({
                'date': dates, 'session_id': np.arange(len(dates)), 'rate_series': series,
                'curve': source, 'tenor_years': tenor, 'observed_yield_pct': observed.to_numpy(),
                'yield_level_pct': level.to_numpy(), 'yield_forward_filled': (level.notna() & observed.isna()).to_numpy(),
                'yield_change_1_bps': (100 * observed.diff()).to_numpy(),
                'yield_change_5_bps': (100 * observed.diff(5)).to_numpy(),
                'price': np.asarray(price),
            }))
    db.register('rate_features', pd.concat(frames, ignore_index=True))
    write_query(db, price_features('SELECT * FROM rate_features', 'rate_series'),
                out / 'treasury_rates_reference.parquet')


def nearby_prices(raw, symbol):
    book, sheet = EIA_SHEETS[symbol]
    x = pd.read_excel(raw / f'futures/eia_{book}_nearby.xls', sheet_name=sheet, header=2)
    x.columns = ['date', 'c1', 'c2', 'c3', 'c4']
    x['date'] = pd.to_datetime(x['date'], errors='coerce')
    return x.dropna(subset=['date']).set_index('date').sort_index().apply(pd.to_numeric, errors='coerce')


def front_delivery_months(symbol, dates):
    """Map EIA C1 to the delivery month using EIA expiry conventions.

    On the expiry session the old contract is still C1. The next published
    session is the first matching observation of the new C1.
    """
    months = dates.to_period('M')
    result = months + 1
    if symbol in ('HO', 'RB'):
        return result
    expiry = {}
    for month in months.unique():
        if symbol == 'CL':
            pivot = month.start_time + pd.Timedelta(days=24)
            index = dates.searchsorted(pivot, side='right') - 1
            if index < 3 or pivot > dates[-1]:
                continue
            expiry[month] = dates[index - 3]
        else:
            pivot = (month + 1).start_time
            index = dates.searchsorted(pivot)
            if index < 3 or pivot > dates[-1] + pd.Timedelta(days=7):
                continue
            expiry[month] = dates[index - 3]
    expired = np.array([month in expiry and day > expiry[month] for month, day in zip(months, dates)])
    return pd.PeriodIndex.from_ordinals(result.asi8 + expired, freq='M')


def eia_held_return(curve, symbol):
    """Use the same delivery contract at both ends of every return interval."""
    delivery = front_delivery_months(symbol, curve.index)
    changed = pd.Series(delivery.asi8, index=curve.index).diff().eq(1)
    previous = curve['c2'].shift(1)
    today_same_contract = curve['c2'].where(~changed, curve['c1'])
    valid = previous.gt(0) & today_same_contract.gt(0)
    daily = (today_same_contract / previous - 1).where(valid)
    return delivery, changed, daily


def align_futures_returns(daily, dates, aligned_prices):
    """Compound venue-only sessions into the next common market session."""
    mapped = dates.searchsorted(daily.index)
    groups = np.log1p(daily).groupby(mapped)
    sum_log = groups.sum(min_count=1).where(groups.count() == groups.size())
    anchored = aligned_prices.gt(0) & aligned_prices.shift().gt(0)
    aligned_log = pd.Series(sum_log.reindex(np.arange(len(dates))).to_numpy(), index=dates)
    return np.expm1(aligned_log.where(anchored))


def futures_target_frames(dates, symbol, daily, price_observed):
    """Use the return increments after each origin, preserving invalid intervals."""
    for horizon in HORIZONS:
        target = np.expm1(np.log1p(daily).rolling(horizon).sum().shift(-horizon))
        target = target.where(price_observed & price_observed.shift(-horizon, fill_value=False))
        yield pd.DataFrame({
            'origin_date': dates, 'target_date': pd.Series(dates).shift(-horizon),
            'symbol': symbol, 'horizon': horizon, 'target_return': target.to_numpy(),
            'label_valid': target.notna().to_numpy(),
        })


def prepare_eia(db, raw, out, dates):
    curves = {symbol: nearby_prices(raw, symbol) for symbol in EIA_SHEETS}
    native = curves['CL'].index[curves['CL']['c1'].notna()].union(
        curves['NG'].index[curves['NG']['c1'].notna()]).sort_values()
    aligned_frames = []
    label_frames = []
    roll_frames = []
    for symbol, raw_curve in curves.items():
        curve = raw_curve.reindex(native)
        delivery, changed, daily = eia_held_return(curve, symbol)
        active = curve['c2'].notna()
        # Compound any observed EIA sessions when the NYSE calendar is closed.
        quote = curve.reindex(dates)
        daily_aligned = align_futures_returns(daily, dates, quote['c2'])
        spread = (quote['c2'] / quote['c3'] - 1).where(quote['c2'].gt(0) & quote['c3'].gt(0))
        frame = pd.DataFrame({
            'date': dates, 'session_id': np.arange(len(dates)), 'symbol': symbol,
            'settle_nearby_2': quote['c2'].to_numpy(), 'settle_nearby_3': quote['c3'].to_numpy(),
            'curve_spread_2_3': spread.to_numpy(), 'return_1': daily_aligned.to_numpy(),
            'price_observed': quote['c2'].notna().to_numpy(),
            'delivery_month_nearby_2': pd.Series((delivery + 1).astype(str), index=native).where(active).reindex(dates).to_numpy(),
        })
        # Preserve the original daily information. Missed marks stay null.
        for n in (5, 10, 20):
            frame[f'return_{n}'] = np.expm1(np.log1p(frame['return_1']).rolling(n).sum())
        for n in (5, 20):
            frame[f'volatility_{n}'] = frame['return_1'].rolling(n).std()
        aligned_frames.append(frame)
        label_frames.extend(futures_target_frames(dates, symbol, frame['return_1'], frame['price_observed']))
        rolled = changed & active & curve['c2'].shift().notna()
        roll_frames.append(pd.DataFrame({
            'date': native[rolled], 'symbol': symbol,
            'contract_month_before': (delivery + 1).astype(str).to_series(index=native).shift()[rolled].to_numpy(),
            'contract_month_after': (delivery + 1).astype(str)[rolled],
            'previous_settle_held': curve['c2'].shift()[rolled].to_numpy(),
            'same_contract_settle_today': curve['c1'][rolled].to_numpy(),
            'new_contract_settle_today': curve['c2'][rolled].to_numpy(),
            'return_held': daily[rolled].to_numpy(),
        }))
    db.register('energy', pd.concat(aligned_frames, ignore_index=True))
    db.register('targets', pd.concat(label_frames, ignore_index=True))
    write_query(db, 'SELECT * FROM energy ORDER BY date, symbol', out / 'futures_eia_aligned.parquet')
    write_query(db, 'SELECT * FROM targets ORDER BY origin_date, symbol, horizon', out / 'futures_eia_targets.parquet')
    pd.concat(roll_frames, ignore_index=True).sort_values(['date', 'symbol']).to_csv(
        out / 'futures_eia_rolls.csv', index=False)


def prepare_exploratory_futures(db, raw, out):
    source = raw / 'exploratory/futures_front_month_ohlcv.csv'
    write_query(db, f"""
        WITH quotes AS (
            SELECT c.date, c.session_id, replace(symbol, '=F', '') AS symbol,
                   open, high, low, close, volume,
                   open > 0 AND close > 0 AND low > 0 AND isfinite(high)
                   AND high >= greatest(open, close) AND low <= least(open, close) AS valid_ohlc
            FROM read_csv_auto({literal(source)}) q
            JOIN calendar c ON c.date = q.date
            QUALIFY count(*) OVER (PARTITION BY c.date, symbol) = 1
        ), universe AS (
            SELECT c.date, c.session_id, a.symbol FROM calendar c
            CROSS JOIN (SELECT DISTINCT symbol FROM quotes) a
        )
        SELECT u.*, coalesce(q.valid_ohlc, false) AS ohlc_valid,
               CASE WHEN q.valid_ohlc THEN q.close END AS close,
               CASE WHEN q.valid_ohlc THEN q.high / q.low - 1 END AS intraday_range,
               CASE WHEN q.valid_ohlc THEN q.close / q.open - 1 END AS intraday_return,
               CASE WHEN q.volume >= 0 THEN ln(1 + q.volume) END AS log_volume
        FROM universe u LEFT JOIN quotes q USING (date, session_id, symbol)
        ORDER BY date, symbol
    """, out / 'futures_exploratory_intraday.parquet')


def prepare_futures_archives(db, raw, out):
    rows = []
    for symbol, prefix in ARCHIVES.items():
        path = next((raw / 'futures').glob(f'archive_{symbol}_*.zip'))
        with ZipFile(path) as archive:
            for name in archive.namelist():
                if not re.fullmatch(prefix + r'\d{2}[A-Z]\.txt', name, re.I):
                    continue
                with archive.open(name) as stream:
                    for line in csv.reader(line.decode('ascii') for line in stream):
                        if len(line) != 7 or not re.fullmatch(r'\d{6}', line[0]):
                            continue
                        date = datetime.strptime(line[0], '%y%m%d').date()
                        if date.year > 2026:
                            date = date.replace(year=date.year - 100)
                        o, hi, lo, close, volume, oi = map(float, line[1:])
                        if 0 < lo <= min(o, close) <= max(o, close) <= hi:
                            rows.append((date, symbol, Path(name).stem, close, hi / lo - 1, close / o - 1, volume, oi))
    archive = pd.DataFrame(rows, columns=['date', 'symbol', 'contract', 'price', 'intraday_range',
                                         'intraday_return', 'volume', 'open_interest'])
    db.register('archive_quotes', archive)
    query = """
        WITH sessions AS (
            SELECT date, symbol, row_number() OVER (PARTITION BY symbol ORDER BY date) AS session_id
            FROM (SELECT DISTINCT date, symbol FROM archive_quotes)
        )
        SELECT q.*, s.session_id FROM archive_quotes q JOIN sessions s USING (date, symbol)
        QUALIFY count(*) OVER (PARTITION BY date, symbol, contract) = 1
    """
    write_query(db, price_features(query, 'symbol, contract'), out / 'futures_archived_contracts.parquet')


def write_coverage(db, out):
    paths = sorted(out.glob('*.parquet'))
    result = {}
    for path in paths:
        source = parquet(path)
        columns = {v[0] for v in db.execute(f'DESCRIBE SELECT * FROM {source}').fetchall()}
        date = 'date' if 'date' in columns else 'origin_date'
        rows, start, end = db.execute(f'SELECT count(*), min({date}), max({date}) FROM {source}').fetchone()
        report = dict(rows=rows, start=str(start), end=str(end))
        for metric in ('price_observed', 'ohlc_valid', 'label_valid'):
            if metric in columns:
                report[metric] = db.execute(f'SELECT count(*) FILTER (WHERE {metric}) FROM {source}').fetchone()[0]
        result[path.name] = report
    results = db.execute(f"""
        SELECT symbol, horizon, count(*) FILTER (WHERE label_valid),
            min(origin_date) FILTER (WHERE label_valid), max(origin_date) FILTER (WHERE label_valid)
        FROM {parquet(out / 'futures_eia_targets.parquet')}
        GROUP BY symbol, horizon ORDER BY symbol, horizon
    """).fetchall()
    result['targets_by_symbol_horizon'] = [
        dict(symbol=symbol, horizon=horizon, observations=count, start=str(start), end=str(end))
        for symbol, horizon, count, start, end in results
    ]
    common = db.execute(f"""
        WITH common_dates AS (
            SELECT horizon, origin_date
            FROM {parquet(out / 'futures_eia_targets.parquet')}
            WHERE label_valid GROUP BY horizon, origin_date HAVING count(*) = {len(EIA_SHEETS)}
        )
        SELECT horizon, count(*), min(origin_date), max(origin_date)
        FROM common_dates GROUP BY horizon ORDER BY horizon
    """).fetchall()
    result['all_four_energy_targets_valid'] = [
        dict(horizon=horizon, observations=count, start=str(start), end=str(end))
        for horizon, count, start, end in common
    ]
    (out / 'coverage.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')


def build(raw, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f'输出目录已存在：{destination}')
    with TemporaryDirectory(prefix='.prepare-', dir=destination.parent) as temporary:
        work = Path(temporary)
        output = work / 'output'
        output.mkdir()
        with duckdb.connect() as db:
            db.execute(f"SET temp_directory={literal(work / 'duckdb_tmp')}")
            db.execute("SET memory_limit='3GB'; SET threads=3; SET preserve_insertion_order=false")
            dates, calendar_manifest = create_calendar(db, raw)
            write_query(db, 'SELECT * FROM calendar ORDER BY date', output / 'calendar.parquet')
            (output / 'calendar_manifest.json').write_text(json.dumps(calendar_manifest, indent=2) + '\n')
            for label, prepare in (
                ('股票价格与标普历史成分', lambda: prepare_equities(db, raw, output)),
                ('逐券公司债与期限组合', lambda: prepare_bonds(db, raw, output)),
                ('国债利率与零息估值', lambda: prepare_rates(db, raw, output, dates)),
                ('EIA 期货换月与收益标签', lambda: prepare_eia(db, raw, output, dates)),
                ('公开近月期货日内特征', lambda: prepare_exploratory_futures(db, raw, output)),
                ('早期期货逐合约特征', lambda: prepare_futures_archives(db, raw, output)),
            ):
                print(f'正在处理 {label}', flush=True)
                prepare()
            write_coverage(db, output)
        output.rename(destination)
    print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=ROOT / 'raw/public_v1')
    parser.add_argument('--output', type=Path, default=PREPARED)
    args = parser.parse_args()
    build(args.raw.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
