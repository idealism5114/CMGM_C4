"""Run from the repository root with python -m st_v2."""
import argparse
import fcntl
import re
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from .data import Data, ROOT, DEFAULT
from .experiment import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Forward/backward checks only')
    parser.add_argument('--test',action='store_true',help='Score TEST after freezing all checkpoints')
    parser.add_argument('--suite',action='store_true',help='Also train ablations and deep controls')
    parser.add_argument('--seed-count',type=int,default=1)
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--window',type=int,default=60,choices=[20,40,60])
    parser.add_argument('--epochs',type=int,help='Optional epoch cap')
    parser.add_argument('--tag',default='main')
    parser.add_argument('--data-dir',type=Path,default=DEFAULT)
    parser.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]+',args.tag) or min(args.seed_count,args.batch,args.epochs or 1)<1 or args.epochs==0:
        parser.error('Invalid tag, seed count, batch or epoch cap')
    if args.suite and args.window!=60:
        parser.error('Suite includes 20 and 40 day ablations against the 60 day reference')
    torch.set_num_threads(min(torch.get_num_threads(),4))
    data = Data(args.data_dir)
    print('ST V2',data.shape,'window',args.window,'device',args.device,flush=True)
    if args.check:
        from .check import check
        check(data)
        return
    name = 'suite' if args.suite else 'core'
    out = ROOT/'runs/st_v2'/f'{args.tag}_{name}_w{args.window}_n{args.seed_count}'
    out.mkdir(exist_ok=True,parents=True)
    print('Output',out,flush=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(data,args,out)


if __name__=='__main__':
    main()
