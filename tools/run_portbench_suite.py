"""Train and evaluate ST, its ablations and baselines on the PortBench panel."""

import argparse
import fcntl
from pathlib import Path
from shutil import copyfile
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from run_st_multiseed import FULL, frozen_checkpoint

import torch

from cmgm_c4.common import project_root, read, runtime_hashes, save, sha
from cmgm_c4.data.panel import MarketPanel, panel_loader
from cmgm_c4.evaluation.evaluate import evaluate
from cmgm_c4.factory import restore_run
from cmgm_c4.models.horizon import V2_MODELS
from cmgm_c4.reporting import c4_improvement_pct
from cmgm_c4.training.train import train, training_protocol
from cmgm_c4.training.tuning import write_csv
from cmgm_c4.verification import train_val_guard


PANEL_PATH = Path('datasets/portbench_pysystemtrade/processed/v1')
FULL_RUN = Path('runs/portbench_pst_st_v1')


def make_protocol(root, panel, seeds, device):
    config_path = root / 'configs/project.json'
    config = read(config_path)
    models = {f'c4v2/{key}': label for key, label in V2_MODELS.items()}
    models[FULL] = 'ST Full'
    models.update({key: key.split('/')[1] for key in read(root / 'configs/registry.json')
                   if key.startswith('baselines/')})
    settings = {key: training_protocol(key, config['train'], root=root) for key in models}
    for key in models:
        if key.startswith('c4v2/'):
            settings[key]['batch_size'] = 4
    audit = panel.training_audit()
    return dict(id='PORTBENCH_ST_SUITE_V1', seeds=seeds, models=models, model_order=list(models),
                training=settings, selector=config['selector'], device=device,
                panel=audit, dataset_sha256=audit['dataset_sha256'], source_hashes=runtime_hashes(),
                project_sha256=sha(config_path), runner_sha256=sha(Path(__file__)),
                checkpoint_validator_sha256=sha(Path(__file__).with_name('run_st_multiseed.py')))


def reuse_full(source, folder, protocol):
    if not (source / 'COMPLETE.json').is_file():
        return False
    try:
        digest = frozen_checkpoint(source, FULL, 42, protocol)
    except (OSError, ValueError, KeyError) as error:
        print(f'已有 ST Full 与本轮协议不匹配，重新训练。{error}', flush=True)
        return False
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.full-', dir=folder.parent) as temp:
        staged = Path(temp) / 'full'
        staged.mkdir()
        for name in ('COMPLETE.json', 'models_frozen.json', 'best.pt', 'history.json', 'train_val_metrics.json'):
            copyfile(source / name, staged / name)
        if frozen_checkpoint(staged, FULL, 42, protocol) != digest:
            raise ValueError('复制期间原 ST Full 检查点发生变化')
        staged.rename(folder)
    print(f'复用已完成且通过校验的 seed 42 ST Full：{source}', flush=True)
    return True


def panel_hashes(panel):
    return {name: sha(panel.directory / f'{name}.npy') for name in panel.arrays}


def write_report(out, protocol, scores, horizons):
    seeds = protocol['seeds']
    rows, summary = [], []
    columns = [f'test_mae_{h}d' for h in horizons]
    for key in protocol['model_order']:
        label = protocol['models'][key]
        per_seed = []
        for seed in seeds:
            metrics = scores[seed][key]
            values = {col: metrics['horizons'][str(h)]['commodity_macro_MAE']
                      for h, col in zip(horizons, columns)}
            gain = c4_improvement_pct(metrics['primary'], scores[seed][FULL]['primary'])
            per_seed.append(dict(seed=seed, model=key, label=label, **values, st_gain_5d_pct=gain))
        rows.extend(per_seed)
        item = dict(model=key, label=label, seeds=len(seeds))
        for col in [*columns, 'st_gain_5d_pct']:
            values = [row[col] for row in per_seed]
            defined = all(value is not None for value in values)
            item[col + '_mean'] = mean(values) if defined else None
            item[col + '_sd'] = stdev(values) if len(seeds) > 1 and defined else None
        summary.append(item)
    write_csv(out / 'PAIRED_SEEDS.csv', rows)
    write_csv(out / 'TEST_SUMMARY.csv', summary)

    def display(row, col, percent=False):
        value = row[col + '_mean']
        if value is None:
            return '—'
        sd = row[col + '_sd']
        unit = '%' if percent else ''
        number = f'{value:+.3f}' if percent else f'{value:.9f}'
        if sd is None:
            return number + unit
        return f'{number}{unit} ± {sd:.{3 if percent else 9}f}{unit}'

    header = ['模型', *(f'Test MAE{h}' for h in horizons), 'ST 相对 5 日误差降幅']
    lines = ['# PortBench + pysystemtrade 测试集结果', '',
             f'种子 {", ".join(map(str, seeds))}。指标为商品 Macro MAE，越低越好。',
             '5 日降幅按同一种子计算，为（对照 MAE − ST MAE）÷ 对照 MAE × 100%。']
    if len(seeds) > 1:
        lines.append('表格报告均值 ± 种子间样本标准差。')
    lines.extend(['', '| ' + ' | '.join(header) + ' |', '| ' + ' | '.join(['---', *(['---:'] * (len(header)-1))]) + ' |'])
    for row in summary:
        cells = [row['label'], *(display(row, col) for col in columns), display(row, 'st_gain_5d_pct', True)]
        lines.append('| ' + ' | '.join(cells) + ' |')
    result = '\n'.join(lines) + '\n'
    (out / 'REPORT.md').write_text(result, encoding='utf-8')
    return result


def run(root, out, panel, seeds, device):
    protocol = make_protocol(root, panel, seeds, device)
    spec = out / 'PROTOCOL.json'
    if spec.exists() and read(spec) != protocol:
        raise ValueError(f'运行协议已变化，请用 --output 指定新目录：{out}')
    save(spec, protocol)
    if not len(panel.indices['test']):
        raise ValueError('该面板没有测试集')
    jobs = [(seed, key) for seed in seeds for key in protocol['model_order']]
    print(f'面板 {panel.directory}，形状 {panel.shape}，共 {len(jobs)} 个训练与评估任务。', flush=True)

    checkpoints = {}
    with train_val_guard():
        for index, (seed, key) in enumerate(jobs, 1):
            folder = out / f'seed{seed}' / 'models' / key
            if not (folder / 'COMPLETE.json').is_file():
                reused = (key == FULL and seed == 42 and not folder.exists()
                          and reuse_full(root / FULL_RUN, folder, protocol))
                if not reused:
                    print(f'TRAIN {index}/{len(jobs)} seed={seed} {key}', flush=True)
                    train(key, folder, device, resume=folder.exists(), seed=seed,
                          archived_initial=False, data_dir=panel.directory,
                          batch_size=protocol['training'][key]['batch_size'])
            checkpoints[str(folder.relative_to(out))] = frozen_checkpoint(folder, key, seed, protocol)

    if make_protocol(root, panel, seeds, device) != protocol:
        raise ValueError('训练期间代码、配置或 TRAIN/VAL 数据发生变化')
    lock = out / 'TEST_LOCK.json'
    evidence = dict(checkpoints=checkpoints, panel_files=panel_hashes(panel))
    if lock.exists() and read(lock) != evidence:
        raise ValueError('冻结检查点或面板文件与上次评估不一致')
    save(lock, evidence)
    lock_sha = sha(lock)
    print('验证集选模已完成，开始 TEST 评估。', flush=True)

    test_loaders = {}
    scores = {seed: {} for seed in seeds}
    for index, (seed, key) in enumerate(jobs, 1):
        relative = Path(f'seed{seed}') / 'models' / key
        digest = checkpoints[str(relative)]
        record = out / f'seed{seed}' / 'test' / key / 'result.json'
        if record.exists():
            stored = read(record)
            if stored['test_lock_sha256'] != lock_sha or stored['checkpoint_sha256'] != digest:
                raise ValueError(f'已有测试结果与冻结记录不匹配：{record}')
            metrics = stored['metrics']
        else:
            model, checkpoint, frozen, _ = restore_run(out / relative, device)
            if frozen['checkpoint_sha256'] != digest or frozen.get('panel') != protocol['panel']:
                raise ValueError(f'测试检查点或面板不匹配：{relative}')
            best_epoch = checkpoint['epoch']
            del checkpoint
            neutral = key.startswith('baselines/')
            size = protocol['training'][key]['batch_size']
            if (neutral, size) not in test_loaders:
                test_loaders[neutral, size] = panel_loader(panel, 'test', neutral, allow_test=True, batch_size=size)
            metrics, _ = evaluate(model, test_loaders[neutral, size], device, neutral=neutral)
            del model
            save(record, dict(model=key, seed=seed, best_epoch=best_epoch, checkpoint_sha256=digest,
                              test_lock_sha256=lock_sha, metrics=metrics))
        scores[seed][key] = metrics
        print(f"TEST {index}/{len(jobs)} seed={seed} {key} MAE5={metrics['primary']:.9f}", flush=True)

    if panel_hashes(panel) != evidence['panel_files']:
        raise ValueError('评估期间面板文件发生变化')
    result = write_report(out, protocol, scores, panel.horizons)
    save(out / 'COMPLETE.json', dict(models=len(protocol['model_order']), seeds=seeds, test_lock_sha256=lock_sha))
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed-count', type=int, choices=range(1, 11), default=1)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = project_root()
    seeds = list(range(42, 42 + args.seed_count))
    name = 'seed42' if len(seeds) == 1 else f'seeds42-{seeds[-1]}'
    runs = (root / 'runs').resolve()
    out = (args.output or runs / 'portbench_pst_suite' / name).resolve()
    if not out.is_relative_to(runs) or out == runs:
        parser.error('--output 必须是 runs/ 下的子目录')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('当前 Python 环境无法访问 CUDA')
    torch.set_num_threads(4)
    panel = MarketPanel(args.data_dir or root / PANEL_PATH)
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.run.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, f'实验正在运行：{out}\n')
        run(root, out, panel, seeds, args.device)


if __name__ == '__main__':
    main()
