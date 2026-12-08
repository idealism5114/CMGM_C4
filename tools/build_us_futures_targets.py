"""Build all 24 US futures targets from dated contract settlements."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

from prepare_us_market import (
    HORIZONS, PREPARED, ROOT, align_futures_returns, calendar_hash, futures_target_frames, parquet, write_query,
)


MARKETS = {
    'NYMEX': ('CL', 'NG', 'RB', 'HO', 'BZ', 'PL', 'PA'),
    'COMEX': ('GC', 'SI', 'HG'),
    'CBOT': ('ZC', 'ZW', 'KE', 'ZS', 'ZM', 'ZL', 'ZO'),
    'CME': ('LE', 'GF', 'HE'),
    'ICE_US': ('SB', 'KC', 'CC', 'CT'),
}
SYMBOLS = tuple(sorted(symbol for group in MARKETS.values() for symbol in group))
ARCHIVE_ONLY = {'GF', 'HE', 'ZO'}
INPUT = ROOT / 'raw/public_v1/futures/contract_settlements.csv'
DESTINATION = ROOT / 'processed/futures_all_v2'
COLUMNS = ('date', 'symbol', 'contract', 'settlement', 'last_trade_date', 'exit_by')


def read_settlements(path):
    quotes = pd.read_csv(path, dtype={'symbol': 'string', 'contract': 'string'})
    missing = set(COLUMNS) - set(quotes.columns)
    if missing:
        raise ValueError(f'结算价文件缺少列：{", ".join(sorted(missing))}')
    quotes = quotes.loc[:, list(COLUMNS)].copy()
    for name in ('date', 'last_trade_date', 'exit_by'):
        quotes[name] = pd.to_datetime(quotes[name], format='%Y-%m-%d', errors='raise')
    for name in ('symbol', 'contract'):
        quotes[name] = quotes[name].str.strip().str.upper()
        if quotes[name].isna().any() or quotes[name].eq('').any():
            raise ValueError(f'{name} 有空值')
    if quotes[['date', 'last_trade_date', 'exit_by']].isna().any().any():
        raise ValueError('交易日、最后交易日、退出截止日必须齐全')
    if (quotes['exit_by'] > quotes['last_trade_date']).any():
        raise ValueError('exit_by 不能晚于最后交易日')
    quotes['settlement'] = pd.to_numeric(quotes['settlement'], errors='raise')
    quotes['settlement'] = quotes['settlement'].where(np.isfinite(quotes['settlement']))
    quotes = quotes.drop_duplicates()
    if quotes.duplicated(['date', 'symbol', 'contract']).any():
        raise ValueError('同一品种、合约、日期有冲突的结算记录')
    metadata = quotes[['symbol', 'contract', 'last_trade_date', 'exit_by']].drop_duplicates()
    if metadata.duplicated(['symbol', 'contract']).any():
        raise ValueError('同一合约的最后交易日或退出截止日不一致')
    if metadata.duplicated(['symbol', 'last_trade_date']).any():
        raise ValueError('同品种同一最后交易日有多个合约，请先筛选标准期货合约')
    absent = set(SYMBOLS) - set(quotes.loc[quotes['settlement'].notna(), 'symbol'])
    if absent:
        raise ValueError(f'结算价文件仍缺少品种：{", ".join(sorted(absent))}')
    return quotes.loc[quotes['symbol'].isin(SYMBOLS)].copy()


def digest_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def held_returns(quotes, sessions):
    """Choose the second eligible contract after the session's settlement."""
    metadata = (quotes.groupby('contract', as_index=False)
                .agg(first_seen=('date', 'min'), last_trade_date=('last_trade_date', 'first'),
                     exit_by=('exit_by', 'first'))
                .sort_values('last_trade_date'))
    first_seen = metadata['first_seen'].to_numpy()
    deadlines = metadata['exit_by'].to_numpy()
    permitted = (sessions.to_numpy()[:, None] >= first_seen) & (sessions.to_numpy()[:, None] < deadlines)
    contracts = metadata['contract'].to_numpy()
    second = permitted & (np.cumsum(permitted, axis=1) == 2)
    active = pd.Series(contracts[np.argmax(second, axis=1)], index=sessions).where(second.any(axis=1))
    held = active.shift()
    prices = quotes.set_index(['date', 'contract'])['settlement']
    active_prices = prices.reindex(pd.MultiIndex.from_arrays([sessions, active])).to_numpy()
    settled_held = pd.Series(prices.reindex(pd.MultiIndex.from_arrays([sessions, held])).to_numpy(), index=sessions)
    direct_previous = pd.Series(active_prices, index=sessions).shift()
    active_price = pd.Series(active_prices, index=sessions)
    selected_deadline = held.map(metadata.set_index('contract')['exit_by'])
    valid = direct_previous.gt(0) & settled_held.gt(0) & selected_deadline.gt(sessions)
    daily = (settled_held / direct_previous - 1).where(valid)
    return pd.DataFrame({
        'active_after_settlement': active, 'held_into_settlement': held,
        'active_settlement': active_price, 'held_settlement': settled_held,
        'held_previous_settlement': direct_previous, 'return_1': daily,
        'rolled': active.notna() & held.notna() & active.ne(held),
    })


def inventory(prepared, settlements, out):
    """Report observed inputs and current label availability for the full universe."""
    with duckdb.connect() as db:
        eia = parquet(prepared / 'futures_eia_targets.parquet')
        inputs = parquet(prepared / 'futures_exploratory_intraday.parquet')
        eia_counts = dict(db.execute(f"""
            SELECT symbol, count(*) FROM {eia} WHERE label_valid AND horizon=5 GROUP BY symbol
        """).fetchall())
        exploratory = dict(db.execute(f"""
            SELECT symbol, count(*) FROM {inputs} WHERE ohlc_valid GROUP BY symbol
        """).fetchall())
    contract_rows = {}
    if settlements.is_file():
        source = pd.read_csv(settlements, usecols=['symbol', 'settlement'])
        present = source['settlement'].notna()
        contract_rows = source.loc[present, 'symbol'].str.strip().str.upper().value_counts().to_dict()
    market_for = {symbol: venue for venue, symbols in MARKETS.items() for symbol in symbols}
    report = pd.DataFrame([
        {'symbol': symbol, 'market': market_for[symbol],
         'nearby_ohlc_valid_days': exploratory.get(symbol, 0),
         'current_eia_5d_valid_labels': eia_counts.get(symbol, 0),
         'historical_archive': symbol in ARCHIVE_ONLY,
         'contract_settlement_rows': contract_rows.get(symbol, 0)}
        for symbol in SYMBOLS
    ])
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out, index=False)
    return report


def build(quotes, dates, destination, settlement_sha256):
    if destination.exists():
        raise FileExistsError(f'输出目录已存在：{destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    frames, labels, rolls = [], [], []
    for symbols in MARKETS.values():
        market = quotes.loc[quotes['symbol'].isin(symbols)]
        sessions = pd.DatetimeIndex(market['date'].unique()).sort_values()
        for symbol, group in market.groupby('symbol'):
            marks = held_returns(group, sessions)
            aligned = marks.reindex(dates)
            daily = align_futures_returns(marks['return_1'], dates, aligned['active_settlement'])
            quote_observed = aligned['active_settlement'].gt(0)
            aligned['return_1'] = daily
            aligned['price_observed'] = quote_observed
            for horizon in HORIZONS[1:]:
                aligned[f'return_{horizon}'] = np.expm1(np.log1p(daily).rolling(horizon).sum())
            for window in (5, 20):
                aligned[f'volatility_{window}'] = daily.rolling(window).std()
            frames.append(aligned.rename_axis('date').reset_index().assign(symbol=symbol))
            labels.extend(futures_target_frames(dates, symbol, daily, quote_observed))
            rolls.append(marks.loc[marks['rolled']].rename_axis('date').reset_index().assign(symbol=symbol))

    targets = pd.concat(labels, ignore_index=True)
    coverage = targets.groupby(['symbol', 'horizon'])['label_valid'].sum()
    missing = [f'{symbol}/{horizon}日' for (symbol, horizon), count in coverage.items() if not count]
    if missing:
        raise ValueError(f'以下目标没有有效标签：{", ".join(missing)}')
    complete = targets.loc[targets['label_valid']].groupby(['horizon', 'origin_date']).size()
    common = complete.loc[complete.eq(len(SYMBOLS))].groupby(level='horizon').size()
    with TemporaryDirectory(prefix='.futures-', dir=destination.parent) as temporary:
        out = Path(temporary) / 'output'
        out.mkdir()
        with duckdb.connect() as db:
            db.register('features', pd.concat(frames, ignore_index=True))
            db.register('targets', targets)
            write_query(db, 'SELECT * FROM features ORDER BY date, symbol', out / 'futures_aligned.parquet')
            write_query(db, 'SELECT * FROM targets ORDER BY origin_date, symbol, horizon', out / 'futures_targets.parquet')
        pd.concat(rolls, ignore_index=True).sort_values(['date', 'symbol']).to_csv(out / 'rolls.csv', index=False)
        summary = {
            'symbols': list(SYMBOLS),
            'calendar_sha256': calendar_hash(dates),
            'settlements_sha256': settlement_sha256,
            'valid_labels': coverage.rename('count').reset_index().to_dict(orient='records'),
            'joint_valid_origins': {str(horizon): int(common.get(horizon, 0)) for horizon in HORIZONS},
        }
        (out / 'coverage.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
        out.rename(destination)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settlements', type=Path, default=INPUT)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=DESTINATION)
    parser.add_argument('--status', action='store_true')
    args = parser.parse_args()
    if args.status:
        path = args.prepared / 'all_futures_input_coverage.csv'
        report = inventory(args.prepared, args.settlements, path)
        print(report.to_string(index=False))
        print(path)
        return
    if not args.settlements.is_file():
        parser.exit(1, f'缺少 24 个品种的逐合约结算价文件：{args.settlements}\n')
    try:
        quotes = read_settlements(args.settlements)
        with duckdb.connect() as db:
            dates = pd.DatetimeIndex(db.execute(
                f'SELECT date FROM {parquet(args.prepared / "calendar.parquet")} ORDER BY date'
            ).fetchnumpy()['date'])
        calendar_manifest = json.loads((args.prepared / 'calendar_manifest.json').read_text())
        if calendar_manifest['sessions_sha256'] != calendar_hash(dates):
            raise ValueError('参考交易日历与清单不一致')
        summary = build(quotes, dates, args.output, digest_file(args.settlements))
    except (OSError, ValueError) as error:
        parser.exit(1, f'无法生成全品种标签：{error}\n')
    print(summary['joint_valid_origins'])
    print(args.output)


if __name__ == '__main__':
    main()
