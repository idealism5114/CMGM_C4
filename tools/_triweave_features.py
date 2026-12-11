"""TriWeave's aligned feature formulas ported for the US data builder.

Source: idealism5114/TriWeave, src/triweave/after_close.py,
commit d8d3144eeb4899cb1e8880922ec9f08b4ff36948.
"""
import numpy as np


HORIZONS = (1, 5, 10, 20)


KINDS = ("STOCK_PRICE", "BOND_YIELD", "BOND_WEALTH_INDEX", "FUTURES_CONTINUOUS_PRICE")


PRICE_KINDS = (KINDS[0], KINDS[2], KINDS[3])


def registry():
    rows = []
    def add(name, kinds, source, unit, transform, lookback, output_unit):
        rows.append(dict(index=len(rows), feature_name=name, market_type=list(kinds), economic_type=list(kinds),
                         source_field=source, original_unit=unit, transformation=transform,
                         lookback=lookback, output_unit=output_unit,
                         availability_rule="All required as-of reference quotes valid; available_at <= decision_time"))
    for h in HORIZONS:
        add(f"return_{h}d", PRICE_KINDS, "close or wealth value", "native price/index", "value[t]/value[t-h]-1; all h+1 valid", h+1, "decimal_change")
    for w in (5, 10, 20):
        add(f"ma_deviation_{w}d", PRICE_KINDS, "close or wealth value", "native price/index", "value[t]/mean(last w)-1", w, "fraction")
    for w in (5, 10, 20):
        add(f"volatility_{w}d", PRICE_KINDS, "close or wealth value", "native price/index", "population std of last w one-session changes; not annualized", w+1, "decimal_change")
    add("momentum_5_20", PRICE_KINDS, "close or wealth value", "native price/index", "return_5d-return_20d; return channels also encode short/medium momentum", 21, "decimal_change")
    add("volume_change_1d", (KINDS[0], KINDS[3]), "volume", "stock shares / futures native vendor lots basis unverified", "volume[t]/volume[t-1]-1; denominator >0, numerator >=0", 2, "fraction")
    add("amount_change_1d", (KINDS[0],), "amount", "RMB", "amount[t]/amount[t-1]-1; denominator >0, numerator >=0", 2, "fraction")
    add("turnover_pct", (KINDS[0],), "turnover", "percent", "identity; finite >=0", 1, "percent")
    add("open_interest_change_1d", (KINDS[3],), "open_interest", "native vendor lots basis unverified", "OI[t]/OI[t-1]-1; denominator >0, numerator >=0", 2, "fraction")
    add("ohlc_range", (KINDS[3],), "high,low,close", "native vendor price", "(high-low)/close", 1, "fraction")
    add("quote_available", KINDS, "quality-valid as-of quote mask", "boolean", "indicator including known absence; valid even when quote missing", 1, "boolean")
    add("quote_age_days", KINDS, "reference_date-observation_date", "calendar days", "age, only valid quotes; no carry for stocks/futures", 1, "calendar_days")
    add("yield_level_pct", (KINDS[1],), "value", "percent_per_annum", "identity; not a price", 1, "percent_per_annum")
    for h in HORIZONS:
        add(f"yield_delta_{h}d_bps", (KINDS[1],), "value", "percent_per_annum", "(value[t]-value[t-h])*100", h+1, "basis_points")
    for tenor in ("1Y", "3Y"):
        add(f"term_10Y_{tenor}_bps", (KINDS[1],), "CN_GOV_YIELD_10Y and " + tenor, "percent_per_annum", "(10Y-short)*100, only 10Y node, identical observation_date", 1, "basis_points")
    add("credit_spread_bps", (KINDS[1],), "AAA and government same tenor", "percent_per_annum", "(AAA-gov)*100 on AAA nodes, identical observation_date", 1, "basis_points")
    return rows


def rolling_sum(x, w):
    z = np.concatenate([np.zeros((1,) + x.shape[1:], dtype=x.dtype), np.cumsum(x, axis=0)], axis=0)
    result = np.zeros_like(x)
    if w <= len(x):
        result[w-1:] = z[w:] - z[:-w]
    return result


def complete_window(valid, w):
    return rolling_sum(valid.astype(np.int32), w) == w


def lag(x, h, fill=0):
    r = np.full_like(x, fill)
    if h < len(x):
        r[h:] = x[:-h]
    return r


def feature_panel(aligned, assets, spreads):
    reg = registry()
    t, a = aligned["valid"].shape
    x = np.zeros((t, a, len(reg)), np.float64)
    valid = np.zeros(x.shape, bool)
    applicable = np.zeros((a, len(reg)), bool)
    kinds = np.array([s["economic_type"] for s in assets])
    for r in reg:
        applicable[:, r["index"]] = np.isin(kinds, r["economic_type"])
    index = {r["feature_name"]: r["index"] for r in reg}
    for name in ("term_10Y_1Y_bps", "term_10Y_3Y_bps", "credit_spread_bps"):
        applicable[:, index[name]] = False
    def put(name, value, mask):
        k = index[name]
        m = np.broadcast_to(mask, (t, a)) & applicable[:, k][None] & np.isfinite(value)
        valid[:, :, k] = m
        x[:, :, k] = np.where(m, value, 0)
    q = aligned["valid"]
    value = np.where(q, aligned["value"], 0)
    price_q = aligned.get("price_valid", q) & np.isfinite(value) & (value > 0)
    price = np.where(price_q, value, 0.)
    segments = aligned.get("price_segment")

    def price_window(w):
        window = complete_window(price_q, w)
        if segments is not None:
            window &= segments == lag(segments, w - 1, -1)
        return window

    returns = {}
    for h in HORIZONS:
        previous = lag(value, h)
        previous_price = lag(price, h)
        r = np.divide(price, previous_price, out=np.zeros_like(price),
                      where=previous_price > 0) - 1
        returns[h] = r
        put(f"return_{h}d", r, price_window(h+1))
        put(f"yield_delta_{h}d_bps", (value - previous)*100, complete_window(q, h+1))
    daily_mask = price_window(2)
    daily = np.where(daily_mask, returns[1], 0)
    for w in (5, 10, 20):
        mean = np.zeros_like(price)
        # Use local windows. A quote with no roll-safe level cannot contaminate
        # later windows, and a previous large level cannot erase a small mean.
        if len(price) >= w:
            windows = np.lib.stride_tricks.sliding_window_view(price, w, axis=0)
            mean[w - 1:] = windows.mean(axis=-1)
        good_mean = np.isfinite(mean) & (mean > 0)
        deviation = np.divide(price, mean, out=np.zeros_like(price), where=good_mean) - 1
        put(f"ma_deviation_{w}d", deviation, price_window(w) & good_mean)
        # Causal cumulative sums, no future inputs in numerical cancellation.
        v = np.maximum(rolling_sum(daily*daily, w)/w - (rolling_sum(daily, w)/w)**2, 0)
        put(f"volatility_{w}d", np.sqrt(v), complete_window(daily_mask, w))
    put("momentum_5_20", returns[5]-returns[20], price_window(21))
    for field, name in [("volume", "volume_change_1d"), ("amount", "amount_change_1d"), ("open_interest", "open_interest_change_1d")]:
        z = aligned[field]
        prev = lag(z, 1, np.nan)
        good = q & lag(q, 1, False) & np.isfinite(z) & np.isfinite(prev) & (z >= 0) & (prev > 0)
        put(name, np.divide(z, prev, out=np.zeros_like(z), where=good)-1, good)
    put("turnover_pct", aligned["turnover"], q & (aligned["turnover"] >= 0))
    close = aligned.get("range_close", value)
    put("ohlc_range", np.divide(aligned["high"]-aligned["low"], close,
                               out=np.zeros_like(value), where=close > 0), q & (close > 0))
    put("quote_available", q.astype(float), np.ones_like(q))
    put("quote_age_days", aligned["age_days"], q)
    put("yield_level_pct", value, q)
    ids = [s["asset_id"] for s in assets]
    for name, (long_id, short_id) in spreads.items():
        long, short = ids.index(long_id), ids.index(short_id)
        applicable[long, index[name]] = True
        z = np.zeros_like(value)
        m = np.zeros_like(q)
        z[:, long] = (value[:, long]-value[:, short])*100
        m[:, long] = q[:, long] & q[:, short] & (aligned["observation_day"][:, long] == aligned["observation_day"][:, short])
        put(name, z, m)
    return x, valid, applicable


def transform(x, valid, assets, params):
    z = np.zeros(x.shape, np.float32)
    m = valid.copy()
    for p in params:
        js = [i for i, a in enumerate(assets) if a["economic_type"] == p["economic_type"]]
        k = p["feature_index"]
        if p["insufficient_train_support"]:
            m[:, js, k] = False
            continue
        v = (x[:, js, k]-p["mean_train"]) / p["effective_scale"]
        z[:, js, k] = np.where(m[:, js, k], v, 0).astype(np.float32)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite normalized features")
    return z, m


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
