"""Build a chronological ST panel from the frozen PortBench and futures snapshots."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from _triweave_features import (
    HORIZONS, KINDS, TrainScaler, chained_index, complete_window, feature_panel, registry, transform,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/portbench_pysystemtrade"
DEFAULT_OUTPUT = DATA / "processed/v1"
PROTOCOL = "PORTBENCH_PST_ST_V1"
START, TRAIN_START = "2015-01-02", "2015-04-01"
TRAIN_END, VAL_END, END = "2020-12-31", "2022-12-31", "2024-03-28"
RATES = ("DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS5", "DGS10", "DGS30",
         "DFII5", "DFII10", "DFII30")
ALIASES = {
    "COPPER-micro": "COPPER", "COPPER-mini": "COPPER", "CORN_mini": "CORN",
    "CRUDE_ICE": "CRUDE_W", "CRUDE_W_micro": "CRUDE_W", "CRUDE_W_mini": "CRUDE_W",
    "GAS-LAST": "GAS_US", "GAS-PEN": "GAS_US", "GAS_US_mini": "GAS_US",
    "GASOILINE_micro": "GASOILINE", "GASOILINE_ICE": "GASOILINE",
    "GOLD-mini": "GOLD", "GOLD_micro": "GOLD", "HEATOIL-ICE": "HEATOIL",
    "SOYBEAN_mini": "SOYBEAN", "WHEAT_mini": "WHEAT", "COTTON": "COTTON2",
    "BRENT-LAST": "BRENT_W",
}
INDICES = {"BBCOMM", "GICS"}
FUTURE_FIELDS = ("PRICE", "FORWARD", "CARRY")
MARKETS = ("stock", "bond", "bond", "commodity")


def node(code, kind, source, **metadata):
    return dict(asset_id=code, market=MARKETS[KINDS.index(kind)], economic_type=kind,
                source=source, **metadata)


def calendar(portbench):
    root = portbench / "raw_data/yahoo/equities"
    dates = []
    for ticker in ("QQQ", "IWM", "VTI"):
        table = pd.read_csv(root / f"{ticker}.csv", usecols=["date", "close"])
        use = table.date.between(START, END) & np.isfinite(table.close) & table.close.gt(0)
        index = pd.DatetimeIndex(table.loc[use, "date"])
        if not index.is_unique or not index.is_monotonic_increasing or (index.dayofweek >= 5).any():
            raise ValueError(f"Invalid reference sessions in {ticker}")
        dates.append(index)
    if not all(dates[0].equals(other) for other in dates[1:]):
        raise ValueError("QQQ, IWM and VTI reference calendars disagree")
    return dates[0]


def positive(series):
    values = pd.to_numeric(series, errors="coerce").astype(np.float64)
    return values.where(np.isfinite(values) & values.gt(0))


def observed_prices(frame, dates, date_field, close, volume):
    index = pd.DatetimeIndex(pd.to_datetime(frame[date_field], format="%Y-%m-%d"))
    if not index.is_unique:
        raise ValueError("Repeated observation date within a price series")
    data = pd.DataFrame(dict(value=positive(frame[close]).to_numpy(),
                             volume=pd.to_numeric(frame[volume], errors="coerce").to_numpy()), index=index)
    return data.reindex(dates)


def stock_sources(pb, dates, train):
    equity_cols = pd.read_csv(pb / "processed/equities.csv", nrows=0).columns
    tickers = sorted({c[:-6] for c in equity_cols if c.endswith("_close") and not c.endswith("_adj_close")})
    yahoo = pb / "raw_data/yahoo/equities"
    nasdaq = next((pb / "raw_data/kaggle/equities").rglob("NASDAQ100_Historical_Data.csv"))
    groups = dict(tuple(pd.read_csv(nasdaq, usecols=["Ticker", "Date", "Adj Close", "Volume"])
                        .groupby("Ticker", sort=False)))
    sources, excluded = [], {}
    for ticker in tickers:
        path = yahoo / f"{ticker}.csv"
        if path.is_file():
            values = observed_prices(pd.read_csv(path), dates, "date", "close", "volume")
        elif ticker in groups:
            path = nasdaq
            values = observed_prices(groups[ticker], dates, "Date", "Adj Close", "Volume")
        else:
            excluded[ticker] = "no original price source in downloaded PortBench files"
            continue
        count = int(values.value.notna().to_numpy()[train].sum())
        if count < 60:
            excluded[ticker] = f"only {count} valid TRAIN closes (minimum 60)"
            continue
        sources.append((node("EQ_" + ticker, KINDS[0], str(path.relative_to(pb)), symbol=ticker),
                        values.assign(observed=dates.where(values.value.notna()))))
    if not sources:
        raise ValueError("Stock block is empty")
    return sources, excluded


def bond_sources(pb, dates, train):
    etfs = []
    for path in sorted((pb / "raw_data/yahoo/bonds").glob("*.csv")):
        values = observed_prices(pd.read_csv(path), dates, "date", "close", "volume")
        if values.value.notna().to_numpy()[train].sum() < 60:
            raise ValueError(f"Insufficient TRAIN ETF history: {path.stem}")
        etfs.append((node("ETF_" + path.stem, KINDS[2], str(path.relative_to(pb))),
                     values.assign(observed=dates.where(values.value.notna()))))

    rates = []
    for code in RATES:
        path = pb / "raw_data/fred/bonds" / f"{code}.csv"
        table = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
        if not table.date.is_unique:
            raise ValueError(f"Repeated FRED observation: {code}")
        table.value = pd.to_numeric(table.value, errors="coerce")
        table = table[np.isfinite(table.value)]
        pos = table.date.searchsorted(dates, side="left") - 1
        chosen = table.iloc[np.maximum(pos, 0)].set_index(dates)
        age = (dates - pd.DatetimeIndex(chosen.date)).days.to_numpy()
        valid = (pos >= 0) & (age > 0) & (age <= 5)
        values = pd.DataFrame(dict(value=chosen.value.where(valid),
                                   observed=chosen.date.where(valid)), index=dates)
        rates.append((node("RATE_" + code, KINDS[1], str(path.relative_to(pb)), unit="percent"),
                      values))
    return etfs, rates


def roll_return(previous, current, rows):
    """Compound the old and new contract returns around a simultaneous quote."""
    old_id, new_id = previous.PRICE_CONTRACT, current.PRICE_CONTRACT
    price_columns = [rows[column].where(rows[column + "_CONTRACT"].eq(old_id)) for column in FUTURE_FIELDS]
    old = positive(pd.concat(price_columns, axis=1).bfill(axis=1).iloc[:, 0])
    price_columns = [rows[column].where(rows[column + "_CONTRACT"].eq(new_id)) for column in FUTURE_FIELDS]
    new = positive(pd.concat(price_columns, axis=1).bfill(axis=1).iloc[:, 0])
    overlap = np.flatnonzero(old.notna().to_numpy() & new.notna().to_numpy())
    if not len(overlap):
        return np.nan, None
    first_new = np.flatnonzero(rows.PRICE_CONTRACT.eq(new_id).to_numpy())[0]
    before = overlap[overlap <= first_new]
    chosen = before[-1] if len(before) else overlap[0]
    mark = rows.iloc[chosen].DATETIME
    result = (old.iloc[chosen] / previous.PRICE) * (current.PRICE / new.iloc[chosen]) - 1.
    return result, (mark.isoformat(), float(old.iloc[chosen]), float(new.iloc[chosen]))


def futures_prices(path, calendar):
    frame = pd.read_csv(path, parse_dates=["DATETIME"],
                        dtype={column + "_CONTRACT": str for column in FUTURE_FIELDS})
    frame = frame[frame.DATETIME.between(pd.Timestamp(START), pd.Timestamp(END) + pd.Timedelta(days=1),
                                        inclusive="left") & (frame.DATETIME.dt.dayofweek < 5)]
    frame = frame.sort_values("DATETIME", kind="stable")
    frame["day"] = frame.DATETIME.dt.normalize()
    marks = frame.dropna(subset=["PRICE", "PRICE_CONTRACT"]).groupby("day", sort=False).tail(1).set_index("day")
    marks["PRICE"] = positive(marks.PRICE)
    daily = marks.PRICE.div(marks.PRICE.shift()).sub(1)
    switch = marks.PRICE_CONTRACT.ne(marks.PRICE_CONTRACT.shift())
    rolls = []
    if len(marks):
        daily.iloc[0] = np.nan
    frame = frame.set_index("day")
    for i in np.flatnonzero(switch.to_numpy())[1:]:
        old, new = marks.iloc[i-1], marks.iloc[i]
        day = marks.index[i]
        change, evidence = (np.nan, None)
        if pd.notna(old.PRICE) and pd.notna(new.PRICE):
            rows = frame.loc[[day]]
            change, evidence = roll_return(old, new, rows)
        daily.iloc[i] = change
        rolls.append(dict(date=str(day.date()), old_contract=old.PRICE_CONTRACT,
                          new_contract=new.PRICE_CONTRACT, quote_pair=evidence,
                          return_1=float(change) if np.isfinite(change) else None))

    pos = marks.index.get_indexer(calendar)
    located = pos >= 0
    valid = located & marks.PRICE.notna().reindex(calendar, fill_value=False).to_numpy()
    changes = np.full(len(calendar), np.nan)
    source_returns = daily.to_numpy()
    for i in np.flatnonzero(valid & np.r_[False, valid[:-1]]):
        moves = source_returns[pos[i-1] + 1:pos[i] + 1]
        if len(moves) and np.isfinite(moves).all() and (moves > -1).all():
            changes[i] = np.prod(1. + moves) - 1.
    values, segments = chained_index(changes, valid)
    aligned = pd.DataFrame(dict(value=values, observed=calendar.where(valid),
                                segment=segments, daily_return=changes), index=calendar)
    return aligned, marks.reindex(calendar), rolls


def make_labels(level, segment, split):
    target = np.zeros((len(split), level.shape[1], len(HORIZONS)), np.float64)
    mask = np.zeros(target.shape, bool)
    for k, h in enumerate(HORIZONS):
        valid = ((segment[:-h] >= 0) & (segment[:-h] == segment[h:])
                 & (split[:-h, None] == split[h:, None]) & (split[:-h, None] != "WARMUP"))
        value = np.divide(level[h:], level[:-h], out=np.ones_like(level[h:]), where=valid) - 1.
        target[:-h, :, k] = np.where(valid, value, 0.)
        mask[:-h, :, k] = valid
    return target, mask


def future_sources(pst, dates, split, source_inventory):
    rows, marks, roll_records, excluded = [], {}, [], {}
    train = split == "TRAIN"
    validation = split == "VAL"
    for code, meta in sorted(source_inventory.items()):
        if code in INDICES or code in ALIASES:
            excluded[code] = ("broad commodity index" if code in INDICES else f"represented by {ALIASES[code]}")
            continue
        path = pst / "multiple_prices_csv" / f"{code}.csv"
        aligned, quotes, rolls = futures_prices(path, dates)
        _, validity = make_labels(aligned.value.to_numpy()[:, None], aligned.segment.to_numpy()[:, None], split)
        n5, n20 = (int(validity[train, 0, HORIZONS.index(h)].sum()) for h in (5, 20))
        if n5 < 120 or n20 < 60:
            excluded[code] = f"TRAIN valid labels: 5d={n5}, 20d={n20}; minima 120 and 60"
            continue
        val_counts = validity[validation, 0].sum(axis=0)
        if (val_counts < 30).any():
            excluded[code] = f"VAL valid labels at {HORIZONS}d: {val_counts.tolist()}; minimum 30 each"
            continue
        info = node("FUT_" + code, KINDS[3], f"multiple_prices_csv/{code}.csv",
                    symbol=code, currency=meta["currency"], region=meta["region"],
                    family=meta["market_group"], description=meta["description"], role="input_and_target")
        rows.append((info, aligned))
        marks[info["asset_id"]] = quotes[["DATETIME", "PRICE", "PRICE_CONTRACT"]].assign(
            daily_return=aligned.daily_return)
        roll_records.extend(dict(asset_id=info["asset_id"], **row) for row in rolls)
    return rows, marks, roll_records, excluded


def make_features(rows, dates, train):
    assets = [asset for asset, _ in rows]
    values = [frame for _, frame in rows]
    value = np.column_stack([frame.value for frame in values])
    obs = np.column_stack([frame.observed.to_numpy(dtype="datetime64[D]") for frame in values])
    ages = (dates.to_numpy(dtype="datetime64[D]")[:, None] - obs).astype("timedelta64[D]")
    q = np.isfinite(value) & ~np.isnat(obs)
    observed_age = ages.astype(np.float64)
    aligned = dict(value=value, valid=q, quote_valid=q, observation_day=obs,
                   age_days=np.where(q, observed_age, np.nan))
    for name in ("volume", "amount", "turnover", "open_interest", "high", "low"):
        aligned[name] = np.column_stack([frame[name] if name in frame else np.full(len(dates), np.nan)
                                         for frame in values])
    aligned["price_segment"] = np.column_stack([frame.segment if "segment" in frame else np.zeros(len(dates), np.int32)
                                                 for frame in values])
    spreads = {"term_10Y_1Y_bps": ("RATE_DGS10", "RATE_DGS1")}
    x, valid, applicable = feature_panel(aligned, assets, spreads)
    applicable &= valid[train].any(axis=0)
    valid &= applicable[None]
    scaler = TrainScaler(epsilon=1e-8, minimum_count=30)
    for kind in KINDS:
        indices = [i for i, a in enumerate(assets) if a["economic_type"] == kind]
        scaler.add(kind, x[train][:, indices], valid[train][:, indices])
    params = scaler.params()
    features, mask = transform(x, valid, assets, params)
    end = np.flatnonzero(train)[-1] + 1
    prefix_x, prefix_valid, _ = feature_panel({k: v[:end] for k, v in aligned.items()}, assets, spreads)
    np.testing.assert_array_equal(prefix_x, x[:end])
    np.testing.assert_array_equal(prefix_valid & applicable, valid[:end])
    prefix_scaled, prefix_scaled_mask = transform(prefix_x, prefix_valid & applicable, assets, params)
    np.testing.assert_array_equal(prefix_scaled, features[:end])
    np.testing.assert_array_equal(prefix_scaled_mask, mask[:end])
    assert np.isfinite(features).all() and not np.any(features[~mask])
    assert (observed_age[q] >= 0).all()
    return assets, features, mask, applicable, q, obs, params


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def is_reference_only(source_name, filename):
    # Features and labels are rebuilt from contract-identified multiple prices.
    return source_name == "pysystemtrade" and filename.startswith("data/futures/adjusted_prices_csv/")


def build(source, destination):
    sys.path.insert(0, str(ROOT / "src"))
    from cmgm_c4.common import read, sha
    from cmgm_c4.data.panel import MarketPanel

    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    inventory = read(source / "DOWNLOAD_COVERAGE.json")
    missing_references = []
    for name in ("portbench", "pysystemtrade"):
        manifest = read(source / (name.upper() + "_DOWNLOAD.json"))
        assert not manifest["failures"] and inventory[name]["revision"] == manifest["revision"]
        for item in manifest["files"]:
            filename = item["path"]
            path = source / "raw" / name / filename
            if is_reference_only(name, filename) and not path.exists():
                missing_references.append(f"{name}/{filename}")
                continue
            if not path.is_file() or path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
                raise ValueError(f"Frozen source file changed: {path}")
    if missing_references:
        print(f"已验证训练所需源文件，缺少 {len(missing_references)} 个参考归档。", flush=True)
    pb = source / "raw/portbench"
    pst = source / "raw/pysystemtrade/data/futures"
    dates = calendar(pb)
    day = dates.to_numpy(dtype="datetime64[D]").astype("U10")
    split = np.select([day < TRAIN_START, day <= TRAIN_END, day <= VAL_END],
                      ["WARMUP", "TRAIN", "VAL"], default="TEST")
    train = split == "TRAIN"
    stocks, stock_excluded = stock_sources(pb, dates, train)
    etfs, rates = bond_sources(pb, dates, train)
    futures, marks, rolls, future_excluded = future_sources(
        pst, dates, split, inventory["pysystemtrade"]["multiple_price_instruments"])
    rows = stocks + etfs + rates + futures
    print(f"Aligned {len(stocks)} equities, {len(etfs) + len(rates)} bonds and {len(futures)} commodity codes.",
          flush=True)
    assets, x, feature_mask, applicable, quotes, observed, params = make_features(rows, dates, train)
    targets = [asset for asset, _ in futures]
    levels = np.column_stack([frame.value for _, frame in futures])
    segments = np.column_stack([frame.segment for _, frame in futures])
    daily = np.column_stack([frame.daily_return for _, frame in futures])
    labels, mask = make_labels(levels, segments, split)
    for k, h in enumerate(HORIZONS):
        independent = np.prod(1. + np.lib.stride_tricks.sliding_window_view(daily[1:], h, axis=0), axis=-1) - 1.
        np.testing.assert_allclose(labels[:-h, :, k][mask[:-h, :, k]],
                                   independent[mask[:-h, :, k]], rtol=1e-10, atol=1e-12)
        assert np.array_equal(mask[:-h, :, k],
                              np.isfinite(independent) & (split[:-h, None] == split[h:, None])
                              & (split[:-h, None] != "WARMUP"))
    shape = dict(nodes=len(assets), stocks=len(stocks), bonds=len(etfs)+len(rates),
                 targets=len(targets), features=x.shape[-1])
    split_summary = {}
    for name in ("TRAIN", "VAL", "TEST"):
        part = split == name
        counts = mask[part].sum(axis=0)
        if (counts == 0).any():
            missing = [(targets[j]["asset_id"], HORIZONS[k]) for j, k in np.argwhere(counts == 0)]
            raise ValueError(f"{name} has missing target/horizon pairs: {missing}")
        split_summary[name] = dict(start=day[part][0], end=day[part][-1], sessions=int(part.sum()),
                                   origins=int(mask[part].any(axis=(1, 2)).sum()),
                                   valid_labels=dict(zip(HORIZONS, counts.sum(axis=0).tolist())),
                                   min_labels_per_target=dict(zip(HORIZONS, counts.min(axis=0).tolist())),
                                   by_target={a["asset_id"]: dict(zip(HORIZONS, count.tolist()))
                                              for a, count in zip(targets, counts)})
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".panel-", dir=destination.parent) as temp:
        out = Path(temp) / "output"
        out.mkdir()
        arrays = dict(reference_dates=day, split=split, features=x, input_valid_mask=quotes,
                      feature_valid_mask=feature_mask, feature_applicable_mask=applicable,
                      labels=labels, label_valid_mask=mask, observation_day=observed,
                      futures_index=levels, futures_segment=segments, futures_daily_return=daily)
        for name, values in arrays.items():
            np.save(out / (name + ".npy"), values, allow_pickle=False)
        marks_dir = out / "futures_marks"
        marks_dir.mkdir()
        for asset_id, data in marks.items():
            data.to_csv(marks_dir / f"{asset_id}.csv", index_label="reference_date")
        coverage = dict(protocol_id=PROTOCOL, feature_shape=list(x.shape), st_shape=shape,
                        full_target_coverage=True, splits=split_summary,
                        target_families=dict(Counter(a["family"] for a in targets)),
                        excluded_stocks=stock_excluded, excluded_futures=future_excluded)
        write_json(out / "coverage.json", coverage)
        write_json(out / "asset_manifest.json", assets)
        write_json(out / "target_manifest.json", dict(target_ids=[a["asset_id"] for a in targets],
                   horizons=list(HORIZONS), label_type="decimal_return", targets=targets))
        write_json(out / "feature_registry.json", registry())
        write_json(out / "scaler_params.json", params)
        write_json(out / "roll_events.json", rolls)
        write_json(out / "protocol.json", dict(
            protocol_id=PROTOCOL, source_revisions={k: v["revision"] for k, v in inventory.items()},
            reference_calendar="Observed QQQ sessions, cross-checked against IWM and VTI",
            information_cutoff="After archive date D, benchmark prediction as of 08:00 America/New_York on calendar day D+1",
            treasury_availability="FRED day strictly earlier than reference date, as-of carry <=5 calendar days",
            futures_mark="Last available native PRICE record of the archive day on weekdays",
            roll_rule="Same timestamp old/new contract quotes, compound the two legs in local currency; missing links masked",
            stock_prices="PortBench raw Yahoo close or Nasdaq adjusted close without filling gaps",
            normalization="TRAIN-only pooled standardization by economic type and feature",
            selection=("Stock >=60 TRAIN closes; commodity >=120 TRAIN 5d, >=60 TRAIN 20d and "
                       ">=30 VAL labels per horizon; remove declared aliases/indices. TEST is only audited."),
            label_boundary="Compounded returns only with complete reference-session path inside the same split",
            feature_builder_sha256=sha(Path(__file__)), shared_features_sha256=sha(Path(__file__).with_name("_triweave_features.py")),
        ))
        panel = MarketPanel(out)
        for group in ("train", "val", "test"):
            for neutral in (False, True):
                ds = panel.dataset(group, neutral, allow_test=group == "test")
                assert len(ds) == split_summary[group.upper()]["origins"]
                for data in (ds[0], ds[-1]):
                    assert tuple(data["X"].shape) == (20, len(targets)+4 if neutral else len(assets), x.shape[-1])
                    assert tuple(data["Y"].shape) == (len(HORIZONS), len(targets))
        audit = dict(status="PASS", shape=shape, scalers_fitted_on_train=True,
                     train_prefix_features_equal=True, required_source_files_hash_verified=True,
                     source_files_hash_verified=not missing_references, missing_reference_files=missing_references,
                     label_recomputed_from_daily_links=True, label_boundaries_verified=True,
                     read_verified=["ST", "Deep V3"], training_audit=panel.training_audit(),
                     roll_events=len(rolls), valid_roll_events=sum(row["return_1"] is not None for row in rolls))
        write_json(out / "AUDIT.json", audit)
        out.rename(destination)
    print(json.dumps(dict(output=str(destination), **audit), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.source.resolve(), args.output.resolve())
