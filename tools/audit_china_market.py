"""Read-only numerical audit of the frozen domestic Research23 data."""
import argparse
import json
from pathlib import Path

import numpy as np

from import_china_market import MANIFEST, ROOT, check_file


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def array(folder, name):
    return np.load(folder / f'{name}.npy', mmap_mode='r', allow_pickle=False)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_panel(folder, dimensions):
    dates = array(folder, 'reference_dates').astype(str)
    days = dates.astype('datetime64[D]').astype(np.int64)
    require(len(days) and np.all(np.diff(days) > 0), '交易日乱序或重复')
    shape = (len(days), dimensions['nodes'])
    quotes = array(folder, 'input_valid_mask')
    observed = array(folder, 'observation_day')
    available = array(folder, 'available_at')
    decision = array(folder, 'decision_time')
    age = array(folder, 'age_days')
    accepted = array(folder, 'source_observation_acceptance_mask')
    require(quotes.dtype == np.bool_ and all(a.shape == shape for a in
            (quotes, observed, available, age, accepted)), '报价元数据形状错误')
    require(np.array_equal(decision, days * 86400 + 12 * 3600), '预测截点偏离北京时间 20:00')
    elapsed = days[:, None] - observed
    require(np.all(~quotes | ((elapsed >= 0) & (elapsed == age) &
            (available >= 0) & (available <= decision[:, None]) & accepted)),
            '有效报价使用了未来、过期标记不一致或隔离记录')
    stock_end = dimensions['stocks']
    bond_end = stock_end + dimensions['bonds']
    require(not np.any(quotes[:, :stock_end] & (age[:, :stock_end] != 0)) and
            not np.any(quotes[:, bond_end:] & (age[:, bond_end:] != 0)), '股票或期货沿用了旧报价')
    require(not np.any(quotes[:, stock_end:bond_end] &
            ((age[:, stock_end:bond_end] < 1) | (age[:, stock_end:bond_end] > 5))),
            '债券报价时滞超出 1–5 个自然日')
    features = array(folder, 'features')
    valid = array(folder, 'feature_valid_mask')
    applicable = array(folder, 'feature_applicable_mask')
    feature_shape = (*shape, dimensions['features'])
    require(features.shape == valid.shape == feature_shape and
            applicable.shape == feature_shape[1:] and valid.dtype == applicable.dtype == np.bool_,
            '特征或掩码形状错误')
    for start in range(0, len(days), 128):
        values = features[start:start + 128]
        mask = valid[start:start + 128]
        require(np.isfinite(values).all() and not np.any(values[~mask]) and
                not np.any(mask & ~applicable), f'特征有效性或占位值异常，起始交易日 {dates[start]}')
    return dates, quotes


def audit_scaler(folder, dates, assets, protocol):
    raw = array(folder, 'unscaled_features')
    raw_mask = array(folder, 'unscaled_feature_valid_mask')
    values = array(folder, 'features')
    mask = array(folder, 'feature_valid_mask')
    start, end = protocol['splits']['TRAIN']
    train = np.flatnonzero((dates >= start) & (dates <= end))
    types = np.array([a['economic_type'] for a in assets])
    groups = read_json(folder / 'scaler_params.json')
    rules = protocol['normalization']
    for group in groups:
        k = group['feature_index']
        ids = np.flatnonzero(types == group['economic_type'])
        sample = raw[:, :, k][np.ix_(train, ids)]
        fit = sample[raw_mask[:, :, k][np.ix_(train, ids)]]
        mean, std = (fit.mean(), fit.std()) if len(fit) else (0., 0.)
        scale = max(std, rules['epsilon'])
        enough = len(fit) >= rules['minimum_train_count']
        message = f"标准化异常：{group['economic_type']}/{group['feature_name']}"
        require(len(fit) == group['valid_train_count'] and enough != group['insufficient_train_support'] and
                np.allclose([mean, std, scale], [group['mean_train'], group['std_train'],
                group['effective_scale']], rtol=1e-10, atol=1e-12), message)
        expected_mask = raw_mask[:, ids, k] & enough
        transformed = np.where(expected_mask, (raw[:, ids, k] - group['mean_train']) /
                               group['effective_scale'], 0).astype(np.float32)
        require(np.array_equal(expected_mask, mask[:, ids, k]) and
                np.array_equal(transformed, values[:, ids, k]), message)
    return len(groups)


def audit_split(panel_path, baseline_path, dates, quotes, split, cfg, protocol):
    targets = cfg['targets']
    horizons = cfg['horizons']
    n = len(targets)
    start, end = protocol['splits'][split.upper()]
    origins = array(panel_path, f'{split}_origin_indices')
    windows = array(panel_path, f'{split}_window_indices')
    labels = array(panel_path, f'{split}_targets')
    mask = array(panel_path, f'{split}_label_valid_mask')
    require(origins.ndim == 1 and len(origins) and np.all(np.diff(origins) > 0) and
            np.all((origins >= 0) & (origins < len(dates))), f'{split} 预测起点无效')
    require(labels.shape == mask.shape == (len(origins), len(horizons), n) and mask.dtype == np.bool_,
            f'{split} 标签形状错误')
    require(np.array_equal(windows, np.maximum(origins[:, None] + np.arange(-19, 1), -1)),
            f'{split} 输入窗口包含未来日期或索引不一致')
    candidate = np.flatnonzero((dates >= start) & (dates <= end))
    require(len(candidate), f'{split} 没有划分内的参考交易日')
    expected = np.zeros((len(dates), len(horizons), n), dtype=bool)
    endpoints = np.full((len(dates), len(horizons)), -1, dtype=np.int32)
    prefix = np.concatenate((np.zeros((1, n), int), (~quotes[:, -n:]).cumsum(axis=0)))
    for k, h in enumerate(horizons):
        eligible = candidate[candidate + h <= candidate[-1]]
        target_dates = eligible + h
        expected[eligible, k] = prefix[target_dates + 1] == prefix[eligible]
        endpoints[eligible, k] = target_dates
    require(np.array_equal(origins, np.flatnonzero(expected.any(axis=(1, 2)))) and
            np.array_equal(mask, expected[origins]), f'{split} 标签掩码、缺失窗口或划分边界不一致')
    require(np.isfinite(labels).all() and not np.any(labels[~mask]), f'{split} 标签非有限或占位值异常')
    if split != 'test':
        require(np.array_equal(array(panel_path, f'{split}_endpoint_indices'), endpoints[origins]) and
                np.array_equal(array(panel_path, f'{split}_anchor_indices'), origins), f'{split} 锚点或终点不一致')
        prices = array(panel_path, 'aligned_values')[:, -n:]
        for k, h in enumerate(horizons):
            rows, columns = np.where(mask[:, k])
            idx = origins[rows]
            actual = (prices[idx + h, columns] / prices[idx, columns] - 1).astype(np.float32)
            require(np.array_equal(actual, labels[rows, k, columns]), f'{split} {h} 日收益无法复算')
    baseline_origins = array(baseline_path, f'{split}_origin_indices')
    baseline_dates = array(baseline_path, 'reference_dates')[baseline_origins].astype(str)
    origin_dates = dates[origins]
    require(np.array_equal(baseline_dates, origin_dates) and
            np.array_equal(array(baseline_path, f'{split}_targets'), labels) and
            np.array_equal(array(baseline_path, f'{split}_label_valid_mask'), mask),
            f'{split} ST 与 baseline 的起点、标签或掩码不一致')
    years = origin_dates.astype('U4')
    five = mask[:, horizons.index(5)]
    stock_end = cfg['shape']['stocks']
    bond_end = stock_end + cfg['shape']['bonds']
    market_coverage = {market: float(quotes[candidate, start:end].mean())
                       for market, start, end in (('stock', 0, stock_end), ('bond', stock_end, bond_end),
                                                  ('future', bond_end, quotes.shape[1]))}
    return dict(first_origin=origin_dates[0], last_origin=origin_dates[-1], origins=len(origins),
                reference_dates=len(candidate), possible_labels_per_horizon=len(origins) * n,
                quote_coverage_by_market=market_coverage,
                valid_labels=dict(zip(horizons, mask.sum(axis=(0, 2)).tolist())),
                origins_with_5d_labels=int(five.any(axis=1).sum()),
                valid_5d_by_target=dict(zip(targets, five.sum(axis=0).tolist())),
                valid_5d_by_year={year: int(five[years == year].sum()) for year in sorted(set(years))},
                returns_recomputed_from_prices=split != 'test')


def audit_test_release(train, test, train_dates, test_dates, test_start, scaler_sha):
    evidence = read_json(test / 'audit.json')
    # CMGM's original release used "prefix" and did not record a scaler digest.
    prefix_key = 'prefix_equal' if 'prefix_equal' in evidence else 'prefix'
    prefix = evidence.get(prefix_key)
    require(isinstance(prefix, dict) and prefix and all(v is True for v in prefix.values()),
            '测试归档缺少通过的历史面板核对记录')
    require(evidence.get('scaler_refitted') is False, '测试归档未确认复用训练期标准化参数')
    if 'scaler_sha256' in evidence:
        require(evidence['scaler_sha256'] == scaler_sha, '测试归档的标准化参数指纹不一致')

    context = int(np.searchsorted(test_dates, test_start))
    require(context == 19 and np.array_equal(train_dates[-context:], test_dates[:context]),
            '测试集之前的 19 个参考交易日与训练验证面板不一致')
    for name in ('features', 'feature_valid_mask', 'input_valid_mask', 'decision_time',
                 'observation_day', 'available_at', 'source_index', 'age_days',
                 'new_observation', 'trading_status', 'source_observation_acceptance_mask'):
        require(np.array_equal(array(train, name)[-context:], array(test, name)[:context]),
                f'测试集历史窗口与训练验证面板不一致：{name}')
    require(np.array_equal(array(train, 'feature_applicable_mask'), array(test, 'feature_applicable_mask')),
            '测试集特征适用性掩码与训练验证面板不一致')
    return dict(prefix_metadata_field=prefix_key, overlap_dates_verified=context,
                scaler_sha256_verified='scaler_sha256' in evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, help='包含 train_val 等目录的数据根目录')
    parser.add_argument('--include-test', action='store_true', help='同时审计已有测试数据')
    args = parser.parse_args()
    data = args.data_root or ROOT / 'data'
    copy = ROOT / 'datasets/china_market/raw'
    if args.data_root is None and not data.is_dir() and copy.is_dir():
        data = copy
    subsets = {'train_val', 'baseline_train_val'}
    if args.include_test:
        subsets.update(('test_release', 'baseline_test_release'))
    try:
        records = read_json(MANIFEST)['files']
        paths = {Path(row['destination']).relative_to('data'): row for row in records
                 if row['destination'].startswith('data/') and Path(row['destination']).parts[1] in subsets}
        missing = next((path for path in paths if not (data / path).is_file()), None)
        if missing is not None:
            raise FileNotFoundError(f'缺少冻结国内数据文件 {data / missing}')
        for path, row in paths.items():
            check_file(data / path, row)
        cfg = read_json(ROOT / 'configs/project.json')
        train = data / 'train_val'
        protocol = read_json(train / 'protocol.json')
        assets = read_json(train / 'asset_manifest.json')
        require([a['asset_id'] for a in assets[-len(cfg['targets']):]] == cfg['targets'], '商品轴顺序不一致')
        dates, quotes = audit_panel(train, cfg['shape'])
        groups = audit_scaler(train, dates, assets, protocol)
        splits = {s: audit_split(train, data / 'baseline_train_val', dates, quotes, s, cfg, protocol)
                  for s in ('train', 'val')}
        report = dict(dataset=str(data), files_verified=len(paths), scaler_groups=groups, splits=splits)
        if args.include_test:
            test = data / 'test_release'
            test_dates, test_quotes = audit_panel(test, cfg['shape'])
            report['test_release'] = audit_test_release(
                train, test, dates, test_dates, protocol['splits']['TEST'][0],
                paths[Path('train_val/scaler_params.json')]['sha256'])
            splits['test'] = audit_split(test, data / 'baseline_test_release', test_dates, test_quotes,
                                         'test', cfg, protocol)
        print(json.dumps(report, indent=2, ensure_ascii=False))
    except (OSError, ValueError, KeyError, IndexError) as error:
        parser.exit(1, f'国内数据审计未通过：{error}\n')


if __name__ == '__main__':
    main()
