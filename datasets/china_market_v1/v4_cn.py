"""Run the original five-session V4 suite with ChinaData, isolated from US runs."""
import argparse
import fcntl
from pathlib import Path

from panel_cn import ROOT, DEFAULT, ChinaData
import torch
from st_v4.experiment import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=DEFAULT)
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--core',dest='suite',action='store_false')
    parser.add_argument('--seed-count',type=int,default=1)
    parser.add_argument('--batch',type=int,default=1)
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.set_defaults(window=60,top_p=.7,tau=.25,expert_weight=.2,route_weight=.1,ic_weight=.05)
    args = parser.parse_args()
    if min(args.batch,args.seed_count)<1 or (args.epochs is not None and args.epochs<1):
        parser.error('Invalid batch, epochs or seeds')
    torch.set_num_threads(min(4,torch.get_num_threads()))
    group = 'suite' if args.suite else 'core'
    out = ROOT/'runs/st_v4'/f'china_v1_{group}_n{args.seed_count}_b{args.batch}'
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        data = ChinaData(args.data_dir)
        print('中国面板',data.shape,'结果目录',out)
        run(data,args,out)


if __name__=='__main__':
    main()
