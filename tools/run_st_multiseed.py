"""Train ST, its current ablations and all baselines over paired seeds."""

import argparse
import fcntl
import math
from pathlib import Path
from statistics import mean, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import torch

from cmgm_c4.common import project_root, read, runtime_hashes, save, sha
from cmgm_c4.data.dataset import loader
from cmgm_c4.evaluation.evaluate import evaluate
from cmgm_c4.factory import restore_run
from cmgm_c4.models.horizon import V2_MODELS
from cmgm_c4.reporting import c4_improvement_pct
from cmgm_c4.training.train import train, training_protocol
from cmgm_c4.training.tuning import write_csv
from cmgm_c4.verification import train_val_guard


FULL = 'c4v2/full'


def make_protocol(root, seeds, device):
    config_path = root / 'configs/project.json'
    config = read(config_path)
    registry = read(root / 'configs/registry.json')
    models = {f'c4v2/{key}': label for key, label in V2_MODELS.items()}
    models[FULL] = 'ST（Full）'
    models.update({key: key.split('/')[1] for key in registry if key.startswith('baselines/')})
    settings = {key: training_protocol(key, config['train'], root=root) for key in models}
    return dict(id='ST_MULTISEED_V1', seeds=seeds, model_order=list(models), models=models,
                training=settings, selector=config['selector'], device=device,
                initialization='Fresh model construction with the assigned seed for every run',
                dataset_sha256=config['dataset_manifest_sha256'],
                project_sha256=sha(config_path), source_hashes=runtime_hashes(),
                manifest_sha256=sha(root / 'provenance/migration_manifest.json'),
                runner_sha256=sha(Path(__file__)))


def aligned_loaders(split):
    pair = {neutral: loader(split, neutral=neutral, allow_test=split == 'test')
            for neutral in (False, True)}
    standard, neutral = (pair[key].dataset for key in (False, True))
    np.testing.assert_array_equal(standard.dates, neutral.dates)
    for field in ('targets', 'label_valid_mask'):
        key = f'{split}_{field}'
        np.testing.assert_array_equal(standard.a[key], neutral.a[key])
    return pair


def frozen_checkpoint(folder, key, seed, protocol):
    complete = read(folder / 'COMPLETE.json')
    signature = complete['signature']
    expected = dict(identifier=key, protocol=dict(protocol['training'][key], seed=seed),
                    selector=protocol['selector'], dataset_sha256=protocol['dataset_sha256'],
                    source_hashes=protocol['source_hashes'])
    if complete['status'] != 'COMPLETE' or any(signature.get(k) != v for k, v in expected.items()):
        raise ValueError(f'训练记录与多种子协议不匹配：{folder}')

    meta = read(folder / 'models_frozen.json')
    best = min(read(folder / 'history.json'), key=lambda row: row[protocol['selector']])
    val = read(folder / 'train_val_metrics.json')['val']['primary']
    if (meta['identifier'] != key or meta['selection'] != protocol['selector']
            or meta['best_epoch'] != best['epoch'] or not math.isclose(val, best[protocol['selector']], abs_tol=1e-9)
            or sha(folder / meta['checkpoint']) != meta['checkpoint_sha256']):
        raise ValueError(f'验证集选出的检查点与冻结记录不一致：{folder}')
    return meta['checkpoint_sha256']


def report(out, protocol, scores):
    seeds = protocol['seeds']
    model_order = protocol['model_order']
    rows, summary = [], []
    for key in model_order:
        values = [scores[seed][key] for seed in seeds]
        gains = [c4_improvement_pct(value, scores[seed][FULL]) for seed, value in zip(seeds, values)]
        label = protocol['models'][key]
        rows.extend(dict(seed=seed, model=key, label=label, test_MAE5=value, st_gain_pct=gain)
                    for seed, value, gain in zip(seeds, values, gains))
        defined = all(gain is not None for gain in gains)
        summary.append(dict(model=key, label=label, seeds=len(seeds), mean_MAE5=mean(values),
                            sd_MAE5=stdev(values), mean_st_gain_pct=mean(gains) if defined else None,
                            sd_st_gain_pct=stdev(gains) if defined else None))
    write_csv(out / 'PAIRED_SEEDS.csv', rows)
    write_csv(out / 'TEST_SUMMARY.csv', summary)
    lines = ['# ST 多种子实验', '', f'种子为 {", ".join(map(str, seeds))}。',
             '指标为测试集 5 日商品 Macro MAE，越低越好。± 表示种子间样本标准差。',
             '每个 seed 的降幅为（对照 MAE − ST MAE）÷ 对照 MAE × 100%，正值表示 ST 误差更小。', '',
             '| 模型 | Test MAE5（均值 ± 标准差） | ST 相对误差降幅（均值 ± 标准差） |',
             '|---|---:|---:|']
    for row in summary:
        gain = row['mean_st_gain_pct']
        pct = '—' if gain is None else f"{gain:+.3f}% ± {row['sd_st_gain_pct']:.3f}%"
        lines.append(f"| {row['label']} | {row['mean_MAE5']:.9f} ± {row['sd_MAE5']:.9f} | {pct} |")
    result = '\n'.join(lines) + '\n'
    (out / 'REPORT.md').write_text(result, encoding='utf-8')
    return result


def run(out, seeds, device):
    root = project_root()
    protocol = make_protocol(root, seeds, device)
    jobs = [(seed, key) for seed in seeds for key in protocol['model_order']]
    spec = out / 'PROTOCOL.json'
    if spec.exists() and read(spec) != protocol:
        raise ValueError(f'运行参数或代码已变化，请用 --output 指定新目录：{out}')
    save(spec, protocol)

    manifest = read(root / 'provenance/migration_manifest.json')
    config = read(root / 'configs/project.json')
    test_roots = [Path(config[key]) for key in ('test_path', 'baseline_test_path')]
    test_files = [row for row in manifest['files']
                  if any(Path(row['destination']).is_relative_to(path) for path in test_roots)]
    if not all(any(Path(row['destination']).is_relative_to(path) for row in test_files) for path in test_roots):
        raise ValueError('缺少冻结测试集清单。')
    for row in test_files:
        path = root / row['destination']
        if not path.is_file() or path.stat().st_size != row['bytes']:
            raise ValueError(f'缺少完整的冻结测试文件：{path}')

    locks = {}
    with train_val_guard():
        for split in ('train', 'val'):
            aligned_loaders(split)
        for index, (seed, key) in enumerate(jobs, 1):
            folder = out / f'seed{seed}' / 'models' / key
            if not (folder / 'COMPLETE.json').exists():
                print(f'TRAIN {index}/{len(jobs)} seed={seed} {key}', flush=True)
                train(key, folder, device, resume=folder.exists(), seed=seed, archived_initial=False)
            locks[str(folder.relative_to(out))] = frozen_checkpoint(folder, key, seed, protocol)

    if make_protocol(root, seeds, device) != protocol:
        raise ValueError('训练期间代码或配置发生变化。')
    lock = out / 'MODELS_FROZEN.json'
    if lock.exists() and read(lock) != locks:
        raise ValueError('冻结检查点与上次运行不一致。')
    save(lock, locks)
    lock_hash = sha(lock)

    for row in test_files:
        if sha(root / row['destination']) != row['sha256']:
            raise ValueError(f"冻结测试文件发生变化：{row['destination']}")
    test = aligned_loaders('test')
    scores = {seed: {} for seed in seeds}
    for seed, key in jobs:
        relative = Path(f'seed{seed}') / 'models' / key
        digest = locks[str(relative)]
        record = out / f'seed{seed}' / 'test' / key / 'result.json'
        stamp = dict(model=key, seed=seed, checkpoint_sha256=digest, models_frozen_sha256=lock_hash)
        if record.exists():
            data = read(record)
            if any(data[k] != v for k, v in stamp.items()):
                raise ValueError(f'已有测试结果与冻结记录不匹配：{record}')
        else:
            model, _, frozen, _ = restore_run(out / relative, device)
            if frozen['checkpoint_sha256'] != digest:
                raise ValueError(f'测试检查点与验证集选择不一致：{relative}')
            neutral = key.startswith('baselines/')
            metrics, _ = evaluate(model, test[neutral], device, neutral=neutral)
            del model
            data = dict(stamp, metrics=metrics)
            save(record, data)
            print(f"TEST seed={seed} {key} MAE5={metrics['primary']:.9f}", flush=True)
        scores[seed][key] = data['metrics']['primary']

    result = report(out, protocol, scores)
    save(out / 'COMPLETE.json', dict(models=len(jobs), seeds=seeds, lock_sha256=lock_hash))
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed-count', type=int, choices=range(5, 11), default=5)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    runs = (project_root() / 'runs').resolve()
    out = (args.output or runs / 'st_multiseed' / f'seed{args.seed_count}').resolve()
    if out == runs or not out.is_relative_to(runs):
        parser.error('--output 需要是 runs/ 下的子目录')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('当前 Python 环境无法访问 CUDA')
    torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.run.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, f'实验正在运行：{out}\n')
        run(out, list(range(42, 42 + args.seed_count)), args.device)


if __name__ == '__main__':
    main()
