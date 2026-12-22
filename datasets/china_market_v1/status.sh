#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
tail -n 5 fetch.log
python3 - <<'PY'
from pathlib import Path
from collections import Counter
import csv
files=list(Path('runs').glob('*/snapshot_*/coverage.csv'))
if not files:
    print('暂未生成覆盖报告，查看 fetch.log')
    raise SystemExit
path=max(files,key=lambda p:p.stat().st_mtime)
print('最近写入的报告',path)
rows=list(csv.DictReader(path.open()))
for name in ['membership','stock','future','future_proxy','bond']:
    group=[r for r in rows if r['market']==name]
    if group:
        print(name,dict(Counter(r['status'] for r in group)))
        if name!='stock':
            for r in group:print(r['node'],r['status'],r['first'],r['last'],r['rows'],'缺口',r['missing'])
failed=path.with_name('failed.csv')
if failed.exists():
    errors=list(csv.DictReader(failed.open()))
    print('失败',len(errors),failed)
    for e in errors[:5]:print(e)
skipped=path.with_name('skipped.csv')
if skipped.exists():
    print('未请求',dict(Counter(r['task'].rsplit('/',1)[0] for r in csv.DictReader(skipped.open()))))
PY
