"""Build an aligned US panel with TriWeave's 26 features and TRAIN-only scaling."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

from _triweave_features import KINDS, feature_panel, registry, transform
from build_us_futures_targets import DESTINATION as CONTRACTS, INPUT, SYMBOLS
from prepare_us_market import HORIZONS, PREPARED, ROOT, calendar_hash, literal, parquet

RAW = ROOT / "raw/public_v1"
OUTPUT = ROOT / "processed/triweave_v2"
INPUTS_OUTPUT = ROOT / "processed/triweave_v2_inputs"
REGISTRY_HASH = "54e500483f395450858051e6a0faa4b18cc0e394a2a5cefb49b0391aa794ce4f"
BLOCK_SIZE = 32
MARKET_BY_KIND = {
    "STOCK_PRICE": "stock",
    "BOND_YIELD": "bond",
    "BOND_WEALTH_INDEX": "bond",
    "FUTURES_CONTINUOUS_PRICE": "commodity",
}


def asset(code, kind, source):
    return dict(asset_id=code, economic_type=kind, market=MARKET_BY_KIND[kind], source=source)


def st_shape(assets):
    markets = [node["market"] for node in assets]
    stocks, bonds = markets.count("stock"), markets.count("bond")
    commodities = assets[stocks + bonds:]
    if markets != ["stock"] * stocks + ["bond"] * bonds + ["commodity"] * len(SYMBOLS):
        raise ValueError("ST requires contiguous stock, bond and commodity blocks in that order")
    if [node["asset_id"] for node in commodities] != list(SYMBOLS):
        raise ValueError("Commodity node order must match the target axis")
    return dict(nodes=len(assets), stocks=stocks, bonds=bonds, targets=len(SYMBOLS),
                features=len(registry()))


def blank(dates, assets):
    shape = (len(dates), len(assets))
    aligned = {name: np.full(shape, np.nan) for name in
               ("value", "volume", "amount", "turnover", "open_interest", "high", "low", "age_days")}
    aligned["valid"] = np.zeros(shape, bool)
    return aligned


def stock_blocks(db, dates, prepared):
    stocks = db.execute(f"""
        SELECT session_id, asset_id, price, volume
        FROM {parquet(prepared / "sp500_members_aligned.parquet")}
        WHERE asset_id IS NOT NULL
        QUALIFY count(*) OVER (PARTITION BY asset_id, session_id) = 1
                AND price_observed AND intraday_range IS NOT NULL
        ORDER BY asset_id, session_id
    """).df()
    groups = list(stocks.groupby("asset_id", sort=False))
    for start in range(0, len(groups), BLOCK_SIZE):
        group = groups[start:start + BLOCK_SIZE]
        assets = [asset(code, KINDS[0], "FINSABER adjusted close / historical SP500 membership")
                  for code, _ in group]
        aligned = blank(dates, assets)
        for j, (_, rows) in enumerate(group):
            day = rows["session_id"].to_numpy()
            for name, column in (("value", "price"), ("volume", "volume")):
                aligned[name][day, j] = rows[column]
            aligned["valid"][day, j] = True
            aligned["age_days"][day, j] = 0.
        yield assets, aligned, {}


def chained_index(daily_returns, observed):
    """Seed an index at a usable quote, restarting after missing links."""
    levels = np.full(len(observed), np.nan)
    segments = np.full(len(observed), -1, dtype=np.int32)
    segment = -1
    for i in np.flatnonzero(observed):
        change = daily_returns[i]
        linked = i > 0 and observed[i - 1] and np.isfinite(change) and change > -1.
        if linked:
            levels[i] = levels[i - 1] * (1. + change)
        else:
            segment += 1
            levels[i] = 1.
        segments[i] = segment
    return levels, segments


def asof_positions(dates, observed, available):
    """Select the latest published observation, retaining explicit invalid rows."""
    calendar = dates.to_numpy(dtype="datetime64[D]")
    chosen = np.searchsorted(available, calendar, side="right") - 1
    day = np.flatnonzero(chosen >= 0)
    row = chosen[day]
    age = (calendar[day] - observed[row]).astype(int)
    fresh = (age >= 0) & (age <= 5)
    return day[fresh], row[fresh], age[fresh]


def yield_block(dates, raw):
    # Fed nominal and TIPS staff curves are weekly, revisable releases.
    # Keep them in the reference Parquet until vintage availability is known.
    bills = pd.read_csv(raw / "bonds/treasury_bill_rates_2002_2024.csv")
    bills["Date"] = pd.to_datetime(bills["Date"], format="%m/%d/%y")
    frame = bills.set_index("Date").filter(like="COUPON EQUIVALENT").sort_index()
    if not frame.index.is_unique:
        raise ValueError("Duplicate Treasury bill observation dates")
    assets = [asset(code, KINDS[1], "Treasury bill coupon equivalent") for code in frame]
    aligned = blank(dates, assets)
    calendar = dates.to_numpy(dtype="datetime64[D]")
    observed = frame.index.to_numpy(dtype="datetime64[D]")
    next_session = np.searchsorted(calendar, observed, side="right")
    use = next_session < len(calendar)
    day, row, age = asof_positions(dates, observed[use], calendar[next_session[use]])
    for j, (_, series) in enumerate(frame.items()):
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)[use]
        aligned["value"][day, j] = values[row]
        aligned["valid"][day, j] = np.isfinite(values[row])
        aligned["age_days"][day, j] = age
    return assets, aligned, {}


def corporate_block(db, dates, prepared):
    # Old prepared files omit the source day on buckets. Recover it from the
    # same constituents so quote age refers to an observed date.
    constituents = db.execute(f"""
        SELECT date,
            CASE WHEN maturity_years < 3 THEN 'under_3y'
                 WHEN maturity_years < 5 THEN '3_to_5y'
                 WHEN maturity_years < 7 THEN '5_to_7y'
                 WHEN maturity_years < 10 THEN '7_to_10y'
                 WHEN maturity_years < 20 THEN '10_to_20y'
                 WHEN maturity_years >= 20 THEN '20y_plus' END AS maturity_bucket,
            min(observed_date) AS observed_date
        FROM {parquet(prepared / "corporate_bonds.parquet")}
        WHERE price IS NOT NULL GROUP BY date, maturity_bucket
    """).df()
    buckets = db.execute(f"""
        SELECT date, maturity_bucket, n_prices, return_1
        FROM {parquet(prepared / "corporate_bond_buckets_aligned.parquet")}
    """).df().merge(constituents, on=["date", "maturity_bucket"], how="left", validate="one_to_one")
    groups = list(buckets.groupby("maturity_bucket"))
    assets = [asset(f"OSBAP_{name}", KINDS[2], "OSBAP equal-weight quote-return index")
              for name, _ in groups]
    aligned = blank(dates, assets)
    aligned["price_segment"] = np.full(aligned["valid"].shape, -1, dtype=np.int32)
    for j, (_, rows) in enumerate(groups):
        rows = rows.set_index("date").reindex(dates)
        quoted = rows["n_prices"].fillna(0).to_numpy() > 0
        levels, segments = chained_index(rows["return_1"].to_numpy(), quoted)
        observed = rows.loc[quoted, "observed_date"].to_numpy(dtype="datetime64[D]")
        if np.isnat(observed).any():
            raise ValueError("Corporate portfolio quote lacks an observation date")
        day, row, age = asof_positions(dates, observed, dates[quoted].to_numpy(dtype="datetime64[D]"))
        aligned["value"][day, j] = levels[quoted][row]
        aligned["valid"][day, j] = True
        aligned["age_days"][day, j] = age
        aligned["price_segment"][day, j] = segments[quoted][row]
    return assets, aligned, {}


def futures_block(db, dates, raw, active_path, active_source):
    nearby = db.execute(f"""
        SELECT CAST(date AS DATE) AS date, replace(symbol, '=F', '') AS symbol,
               open, high, low, close
        FROM read_csv_auto({literal(raw / "exploratory/futures_front_month_ohlcv.csv")})
        QUALIFY count(*) OVER (PARTITION BY date, symbol) = 1
           AND isfinite(open) AND isfinite(high) AND isfinite(low) AND isfinite(close)
           AND least(open, close, low) > 0
           AND high >= greatest(open, close) AND low <= least(open, close)
    """).df()
    nearby_groups = dict(tuple(nearby.groupby("symbol")))
    active_groups = {}
    if active_path is not None:
        active = db.execute(f"""
            SELECT date, symbol, price_observed, return_1 FROM {parquet(active_path)}
        """).df()
        active_groups = dict(tuple(active.groupby("symbol")))
        if set(active_groups) != set(SYMBOLS):
            raise ValueError("Aligned settlements do not contain all 24 futures symbols")
    assets = []
    for symbol in SYMBOLS:
        sources = [name for group, name in ((active_groups, active_source),
                                            (nearby_groups, "public nearby OHLC")) if symbol in group]
        assets.append(asset(symbol, KINDS[3], " / ".join(sources) or "unavailable"))
    aligned = blank(dates, assets)
    shape = aligned["valid"].shape
    aligned["price_valid"] = np.zeros(shape, bool)
    aligned["price_segment"] = np.full(shape, -1, dtype=np.int32)
    aligned["range_close"] = np.full(shape, np.nan)
    for j, symbol in enumerate(SYMBOLS):
        if symbol in active_groups:
            rows = active_groups[symbol].set_index("date").reindex(dates)
            quoted = rows["price_observed"].eq(True).to_numpy()
            levels, segments = chained_index(rows["return_1"].to_numpy(), quoted)
            aligned["value"][:, j] = levels
            aligned["price_segment"][:, j] = segments
            aligned["price_valid"][:, j] = quoted
            aligned["valid"][:, j] = quoted
        if symbol in nearby_groups:
            rows = nearby_groups[symbol].set_index("date").reindex(dates)
            aligned["valid"][:, j] |= rows["close"].notna().to_numpy()
            for name, column in (("high", "high"), ("low", "low"), ("range_close", "close")):
                aligned[name][:, j] = rows[column]
        aligned["age_days"][aligned["valid"][:, j], j] = 0.
    return assets, aligned, {}


class TrainScaler:
    """Pool TRAIN observations by economic type and feature in asset blocks."""
    def __init__(self, epsilon, minimum_count):
        self.epsilon = epsilon
        self.minimum_count = minimum_count
        self.moments = {
            (kind, r["index"]): (0, 0., 0.)
            for kind in KINDS for r in registry() if kind in r["economic_type"]
        }

    def add(self, kind, values, valid):
        for k in range(values.shape[-1]):
            samples = values[..., k][valid[..., k]]
            if not len(samples):
                continue
            n, mean, m2 = self.moments[kind, k]
            batch_mean = float(samples.mean())
            batch_m2 = float(np.square(samples - batch_mean).sum())
            new_count = n + len(samples)
            delta = batch_mean - mean
            self.moments[kind, k] = (
                new_count, mean + delta * len(samples) / new_count,
                m2 + batch_m2 + delta ** 2 * n * len(samples) / new_count,
            )

    def params(self):
        result = []
        features = registry()
        for (kind, k), (count, mean, m2) in self.moments.items():
            std = float(np.sqrt(m2 / count)) if count else 0.
            constant = bool(count and std == 0.)
            floor = std < self.epsilon
            insufficient = count < self.minimum_count
            result.append(dict(
                economic_type=kind, feature_name=features[k]["feature_name"], feature_index=k,
                valid_train_count=count, mean_train=mean, std_train=std,
                effective_scale=1. if floor else std, constant_flag=constant,
                unit_scale_flag=floor, insufficient_train_support=insufficient,
                statuses=(["CONSTANT_FEATURE"] if constant else [])
                + (["UNIT_SCALE_FOR_NEAR_CONSTANT"] if floor else [])
                + (["INSUFFICIENT_TRAIN_SUPPORT"] if insufficient else []),
            ))
        return result


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_targets(db, out, dates, split, target_path):
    records = db.execute(f"""
        SELECT origin_date, target_date, symbol, horizon, target_return
        FROM {parquet(target_path)}
        WHERE label_valid
    """).df()
    labels = np.zeros((len(dates), len(SYMBOLS), len(HORIZONS)), dtype=np.float64)
    mask = np.zeros(labels.shape, bool)
    origin = dates.get_indexer(records["origin_date"])
    endpoint = dates.get_indexer(records["target_date"])
    if ((origin < 0) | (endpoint < 0)).any() or not np.array_equal(
        endpoint - origin, records["horizon"].to_numpy()
    ):
        raise ValueError("Target dates do not match the reference session calendar")
    if records.duplicated(["origin_date", "symbol", "horizon"]).any():
        raise ValueError("Duplicate futures labels")
    if not np.isfinite(records["target_return"].to_numpy()).all():
        raise ValueError("Valid target records must be finite")
    keep = (split[origin] != "WARMUP") & (split[origin] == split[endpoint])
    j = pd.Index(SYMBOLS).get_indexer(records.loc[keep, "symbol"])
    k = pd.Index(HORIZONS).get_indexer(records.loc[keep, "horizon"])
    if (j < 0).any() or (k < 0).any():
        raise ValueError("Unknown target symbol or horizon")
    labels[origin[keep], j, k] = records.loc[keep, "target_return"]
    mask[origin[keep], j, k] = True
    valid_labels = {}
    joint_counts = {}
    for name in ("TRAIN", "VAL", "TEST"):
        part = mask[split == name]
        counts = part.sum(axis=0)
        missing = np.argwhere(counts == 0)
        if missing.size:
            pairs = ", ".join(f"{SYMBOLS[j]}/{HORIZONS[k]}d" for j, k in missing)
            raise ValueError(f"{name} lacks valid labels for {pairs}")
        valid_labels[name] = {symbol: dict(zip(HORIZONS, counts[j].tolist()))
                              for j, symbol in enumerate(SYMBOLS)}
        joint_counts[name] = dict(zip(HORIZONS, part.all(axis=1).sum(axis=0).tolist()))
    np.save(out / "labels.npy", labels)
    np.save(out / "label_valid_mask.npy", mask)
    return dict(valid_labels=valid_labels, all_24_targets_valid_origins=joint_counts)


def build(prepared, raw, contracts, output, train_start, train_end, val_end, epsilon,
          minimum_train_count, features_only):
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if not train_start <= train_end < val_end:
        raise ValueError("Expected train_start <= train_end < val_end")
    if not np.isfinite(epsilon) or epsilon <= 0 or minimum_train_count < 1:
        raise ValueError("Scaler requires a positive epsilon and minimum count")
    active_path = target_path = source = None
    if not features_only:
        if not (contracts / "coverage.json").is_file():
            raise FileNotFoundError(
                f"Full 24-futures settlements required. Import {INPUT} and run "
                "tools/build_us_futures_targets.py first."
            )
        active_path = contracts / "futures_aligned.parquet"
        target_path = contracts / "futures_targets.parquet"
        source = json.loads((contracts / "coverage.json").read_text())
        if source["symbols"] != list(SYMBOLS) or not active_path.is_file() or not target_path.is_file():
            raise ValueError("Incomplete dated contract settlements output")

    output.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as db, TemporaryDirectory(prefix=".triweave-", dir=output.parent) as tmp:
        calendar = db.execute(f"""
            SELECT date, session_id FROM {parquet(prepared / "calendar.parquet")} ORDER BY session_id
        """).df()
        dates = pd.DatetimeIndex(calendar["date"])
        if (not dates.is_unique or not dates.is_monotonic_increasing
                or not np.array_equal(calendar["session_id"], np.arange(len(dates)))):
            raise ValueError("Reference calendar must have ordered unique dates and contiguous session IDs")
        dates_hash = calendar_hash(dates)
        calendar_manifest = json.loads((prepared / "calendar_manifest.json").read_text())
        if calendar_manifest["sessions_sha256"] != dates_hash:
            raise ValueError("Prepared calendar does not match its manifest")
        if source is not None and source["calendar_sha256"] != dates_hash:
            raise ValueError("Contract settlements and prepared inputs have different reference calendars")
        date_strings = dates.to_numpy(dtype="datetime64[D]").astype("U10")
        split = np.select([date_strings < train_start, date_strings <= train_end, date_strings <= val_end],
                          ["WARMUP", "TRAIN", "VAL"], default="TEST")
        train = split == "TRAIN"
        if not train.any():
            raise ValueError("No training sessions in the chosen range")

        bond_blocks = [yield_block(dates, raw), corporate_block(db, dates, prepared)]
        future_block = futures_block(db, dates, raw, active_path, "Dated contract settlements")

        def market_blocks():
            yield from stock_blocks(db, dates, prepared)
            yield from bond_blocks
            yield future_block

        scaler = TrainScaler(epsilon, minimum_train_count)
        assets = []
        for block, aligned, spreads in market_blocks():
            x, valid, _ = feature_panel(aligned, block, spreads)
            scaler.add(block[0]["economic_type"], x[train], valid[train])
            assets.extend(block)
        params = scaler.params()
        graph_shape = st_shape(assets)

        out = Path(tmp) / "output"
        out.mkdir()
        coverage = write_targets(db, out, dates, split, target_path) if target_path is not None else {}
        write_json(out / "feature_registry.json", registry())
        if hashlib.sha256((out / "feature_registry.json").read_bytes()).hexdigest() != REGISTRY_HASH:
            raise ValueError("Registry differs from the frozen China version")
        write_json(out / "scaler_params.json", params)
        write_json(out / "asset_manifest.json", assets)
        write_json(out / "target_manifest.json", dict(
            target_ids=list(SYMBOLS), horizons=list(HORIZONS), label_type="decimal_return",
        ))
        np.save(out / "reference_dates.npy", date_strings)
        np.save(out / "split.npy", split)
        shape = (len(dates), len(assets), len(registry()))
        x_out = np.lib.format.open_memmap(out / "features.npy", mode="w+", dtype=np.float32, shape=shape)
        m_out = np.lib.format.open_memmap(out / "feature_valid_mask.npy", mode="w+", dtype=bool, shape=shape)
        q_out = np.lib.format.open_memmap(out / "input_valid_mask.npy", mode="w+", dtype=bool, shape=shape[:2])
        applicable = np.zeros(shape[1:], dtype=bool)
        counts = np.zeros((len(KINDS), shape[-1]), dtype=np.int64)
        start = 0
        for block, aligned, spreads in market_blocks():
            end = start + len(block)
            if block != assets[start:end]:
                raise ValueError("Asset order changed after fitting normalization")
            x, valid, applicable[start:end] = feature_panel(aligned, block, spreads)
            kind = block[0]["economic_type"]
            scaled, mask = transform(x, valid, block, [p for p in params if p["economic_type"] == kind])
            x_out[:, start:end] = scaled
            m_out[:, start:end] = mask
            q_out[:, start:end] = aligned["valid"]
            counts[KINDS.index(kind)] += mask.sum(axis=(0, 1))
            start = end
        x_out.flush()
        m_out.flush()
        q_out.flush()
        del x_out, m_out, q_out
        np.save(out / "feature_applicable_mask.npy", applicable)

        coverage.update(dict(
            feature_shape=list(shape), first_date=date_strings[0], last_date=date_strings[-1],
            st_shape=graph_shape,
            feature_registry_sha256=REGISTRY_HASH,
            reference_calendar=calendar_manifest,
            asset_counts={kind: sum(a["economic_type"] == kind for a in assets) for kind in KINDS},
            valid_features={
                kind: {r["feature_name"]: int(n) for r, n in zip(registry(), count)}
                for kind, count in zip(KINDS, counts)
            },
            normalization=dict(train_start=train_start, train_end=train_end, ddof=0, epsilon=epsilon,
                               minimum_train_count=minimum_train_count, groups=len(params)),
            split_dates={name: date_strings[split == name][[0, -1]].tolist() if (split == name).any() else []
                         for name in ("WARMUP", "TRAIN", "VAL", "TEST")},
            full_target_coverage=source is not None,
            settlements_sha256=source["settlements_sha256"] if source is not None else None,
        ))
        write_json(out / "coverage.json", coverage)
        out.rename(output)
    print(f"{output}: {shape[0]} sessions × {shape[1]} assets × {shape[2]} channels")
    print(f"Coverage: {output / 'coverage.json'}")


def iso_date(s):
    return pd.Timestamp(s).date().isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=PREPARED)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--contracts", type=Path, default=CONTRACTS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--features-only", action="store_true",
                        help="Export corrected input features while waiting for all 24 settlements. No labels are exported.")
    parser.add_argument("--train-start", type=iso_date, default="2005-10-03")
    parser.add_argument("--train-end", type=iso_date, default="2017-12-31")
    parser.add_argument("--val-end", type=iso_date, default="2020-12-31")
    parser.add_argument("--epsilon", type=float, default=1e-8)
    parser.add_argument("--minimum-train-count", type=int, default=30)
    args = parser.parse_args()
    args.output = args.output or (INPUTS_OUTPUT if args.features_only else OUTPUT)
    try:
        build(**vars(args))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
