"""Run ST V3 from the repository root."""
import argparse
import fcntl
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from st_v2.data import DEFAULT, ROOT, Data
from .experiment import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true', help='Evaluate TEST after all VAL selections')
    parser.add_argument('--check', action='store_true', help='VAL forward/backward only')
    parser.add_argument('--core', dest='suite', action='store_false', help='Only Full, Zero, Median, Ridge')
    parser.add_argument('--seed-count',type=int,default=1)
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--data-dir',type=Path,default=DEFAULT)
    parser.add_argument('--tag',default='main')
    args = parser.parse_args()
    args.window = 60
    if not re.fullmatch('[a-zA-Z0-9_-]+',args.tag) or min(args.seed_count,args.batch)<1 or (
            args.epochs is not None and args.epochs<1):
        parser.error('Invalid tag, seeds, batch or epochs')
    torch.set_num_threads(min(torch.get_num_threads(),4))
    print('ST V3',args.device,args.data_dir,flush=True)
    if args.check:
        from .check import check
        check(Data(args.data_dir),args.device)
        return
    group = 'suite' if args.suite else 'core'
    out = ROOT/'runs/st_v3'/f'{args.tag}_{group}_n{args.seed_count}'
    out.mkdir(parents=True,exist_ok=True)
    print('输出目录',out,flush=True)
    with (out/'.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('同一目录已有任务运行，未重复启动。')
        data = Data(args.data_dir)
        print('面板',data.shape,flush=True)
        run(data,args,out)
        print('ST V3 实验完成',out,flush=True)


if __name__ == '__main__':
    main()
