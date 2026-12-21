"""Run ST V4 from the repository root."""
import argparse
import fcntl
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from .data import ROOT, Data, DEFAULT
from .experiment import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true', help='Evaluate TEST after all VAL selections')
    parser.add_argument('--horizons',action='store_true',help='Independent V4 runs at 5,10,15,20,25,30 days')
    parser.add_argument('--core', dest='suite', action='store_false', help='Only Full, Zero, Median, Ridge')
    parser.add_argument('--seed-count',type=int,default=1)
    parser.add_argument('--batch',type=int,default=2)
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--data-dir',type=Path,default=DEFAULT)
    parser.add_argument('--tag',default='us_v1_f56')
    parser.add_argument("--top-p",type=float,default=.7)
    parser.add_argument("--tau",type=float,default=.25)
    parser.add_argument("--expert-weight",type=float,default=.2)
    parser.add_argument("--route-weight",type=float,default=.1)
    parser.add_argument("--ic-weight",type=float,default=.05)
    args = parser.parse_args()
    import math
    if not 0 < args.top_p <= 1 or not 0 < args.tau < math.inf or not all(
            0 <= w < math.inf for w in (args.ic_weight,args.route_weight,args.expert_weight)):
        parser.error("Invalid routing or loss settings")
    args.window = 60
    if not re.fullmatch('[a-zA-Z0-9_-]+',args.tag) or min(args.seed_count,args.batch)<1 or (
            args.epochs is not None and args.epochs<1):
        parser.error('Invalid tag, seeds, batch or epochs')
    torch.set_num_threads(min(torch.get_num_threads(),4))
    print('ST V4',args.device,args.data_dir,flush=True)
    group = 'suite' if args.suite else 'core'
    if args.horizons:
        if not args.suite:
            parser.error('--core and --horizons are separate experiments')
        group = 'horizons'
    out = ROOT/'runs/st_v4'/f'{args.tag}_{group}_n{args.seed_count}'
    out.mkdir(parents=True,exist_ok=True)
    print('输出目录',out,flush=True)
    with (out/'.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('同一目录已有任务运行，未重复启动。')
        data = Data(args.data_dir)
        print('面板',data.shape,flush=True)
        if args.horizons:
            from .horizons import sweep
            sweep(data,args,out)
        else:
            run(data,args,out)
        print('ST V4 实验完成',out,flush=True)


if __name__ == '__main__':
    main()
