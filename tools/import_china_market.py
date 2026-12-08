"""Copy the frozen domestic dataset into datasets/china_market."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'provenance/migration_manifest.json'
DESTINATION = ROOT / 'datasets/china_market/raw'


def check_file(path, record):
    if path.stat().st_size != record['bytes']:
        raise ValueError(f'文件大小与迁移清单不符：{path}')
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != record['sha256']:
        raise ValueError(f'SHA-256 与迁移清单不符：{path}')


def import_dataset(source, destination, manifest):
    records = {
        Path(record['destination']).relative_to('data'): record
        for record in json.loads(manifest.read_text(encoding='utf-8'))['files']
        if record['destination'].startswith('data/')
    }
    if not records:
        raise ValueError('迁移清单没有国内数据条目')
    if destination.exists():
        for relative, record in records.items():
            check_file(destination / relative, record)
        return len(records)

    missing = [relative for relative in records if not (source / relative).is_file()]
    if missing:
        raise FileNotFoundError(f'{source} 缺少 {len(missing)} 个文件，例如 {missing[0]}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.import-', dir=destination.parent) as temporary:
        staging = Path(temporary) / 'raw'
        for relative, record in records.items():
            output = staging / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / relative, output)
            check_file(output, record)
        try:
            staging.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            for relative, record in records.items():
                check_file(destination / relative, record)
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'data',
                        help='包含 train_val、test_release 和 baseline 数据的原目录')
    args = parser.parse_args()
    try:
        count = import_dataset(args.source, DESTINATION, MANIFEST)
    except (OSError, ValueError) as error:
        parser.exit(1, f'无法导入国内数据：{error}\n')
    print(f'已核验 {count} 个国内数据文件：{DESTINATION}')


if __name__ == '__main__':
    main()
