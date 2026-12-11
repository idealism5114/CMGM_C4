"""Small stable CLI. Training and TEST each require an explicit switch."""
import argparse
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from cmgm_c4.common import project_root,read,save,sha,runtime_hashes,audit_train_val_files
from cmgm_c4.factory import restore,restore_run
from cmgm_c4.data.dataset import loader
from cmgm_c4.data.panel import MarketPanel, panel_loader
from cmgm_c4.evaluation.evaluate import evaluate


def training_panel(args, root):
    """Resolve a new training panel without redirecting archived runs."""
    if args.archived_data:
        return None
    if args.data_dir is not None:
        return MarketPanel(args.data_dir)
    saved_config = args.output / 'config.json'
    recorded_panel = None
    if args.resume and saved_config.is_file():
        recorded_panel = read(saved_config).get('panel')
        if recorded_panel is None:
            return None
        frozen = args.output / 'models_frozen.json'
        if frozen.is_file():
            panel = MarketPanel(read(frozen)['data_dir'])
            if panel.training_audit() != recorded_panel:
                raise ValueError('Recorded training panel fingerprint differs from this run')
            return panel
    default = read(root / 'configs/default_training_data.json')
    if recorded_panel and recorded_panel['dataset_sha256'] != default['dataset_sha256']:
        raise ValueError('Resume this run with its original --data-dir')
    panel = MarketPanel(root / default['panel'])
    if panel.training_audit()['dataset_sha256'] != default['dataset_sha256']:
        raise ValueError('Default TRAIN/VAL panel fingerprint differs from configs/default_training_data.json')
    return panel


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command')
    sub.add_parser('list');sub.add_parser('preflight')
    v=sub.add_parser('verify');v.add_argument('--device',default='cpu')
    e=sub.add_parser('evaluate');e.add_argument('--model',default='c4/full');e.add_argument('--split',choices=['train','val','test'],default='val')
    e.add_argument('--run-dir',type=Path,help='Completed new run; otherwise use migrated frozen checkpoint')
    e.add_argument('--data-dir',type=Path,help='Override the labeled panel path recorded in the completed run')
    e.add_argument('--batch-size',type=int)
    e.add_argument('--allow-test',action='store_true');e.add_argument('--device',default='cpu');e.add_argument('--output',type=Path,required=True)
    s=sub.add_parser('summarize');s.add_argument('--output',type=Path,default=None);s.add_argument('--runs-dir',type=Path)
    t=sub.add_parser('train');t.add_argument('--model',default='c4v2/full');t.add_argument('--device',default='cuda:0')
    t.add_argument('--output',type=Path,required=True);t.add_argument('--execute',action='store_true');t.add_argument('--resume',action='store_true')
    t.add_argument('--lr',type=float);t.add_argument('--weight-decay',type=float)
    data = t.add_mutually_exclusive_group()
    data.add_argument('--data-dir',type=Path,help='Labeled market panel; defaults to the current China TRAIN/VAL panel')
    data.add_argument('--archived-data',action='store_true',help='Use the archived China targets for a historical reproduction')
    t.add_argument('--batch-size',type=int);t.add_argument('--max-epochs',type=int);t.add_argument('--seed',type=int)
    a=p.parse_args();root=project_root();torch.set_num_threads(4)
    if a.command in (None,'list'):
        from cmgm_c4.models.horizon import V2_MODELS
        for key,label in V2_MODELS.items():print('c4v2/'+key,label)
        for k,r in read(root/'configs/registry.json').items():print(k,'epoch',r['best_epoch'],r['selection'])
    elif a.command=='preflight':
        return subprocess.call([sys.executable,'-m','pytest','-q',str(root/'tests')],cwd=root)
    elif a.command=='verify':
        from cmgm_c4.verification import verify
        verify(a.device)
    elif a.command=='evaluate':
        if a.split=='test' and not a.allow_test:raise ValueError('TEST requires --allow-test; never enabled by training')
        if a.output.exists():raise ValueError('Evaluation output must be new; do not overwrite archives')
        if a.batch_size is not None and a.batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        panel_metadata = None
        if a.run_dir:
            m,cp,frozen,cp_path=restore_run(a.run_dir,a.device);a.model=frozen['identifier']
            panel_metadata = frozen.get('panel')
        else:
            if a.data_dir is not None:
                raise ValueError('A parameterized dataset requires --run-dir with a matching checkpoint')
            m,cp=restore(a.model,device=a.device);cp_path=root/read(root/'configs/registry.json')[a.model]['checkpoint']
        neutral = a.model.startswith('baselines/')
        if panel_metadata is not None:
            panel = MarketPanel(a.data_dir or frozen['data_dir'])
            if panel.training_audit() != panel_metadata:
                raise ValueError('Dataset does not match the checkpoint TRAIN/VAL fingerprint')
            size = a.batch_size or cp['signature']['protocol']['batch_size']
            batches = panel_loader(panel, a.split, neutral, a.allow_test, batch_size=size)
        else:
            if a.data_dir is not None:
                raise ValueError('This checkpoint uses the archived China dataset')
            if a.split in ('train','val'):
                audit_train_val_files()
            batches = loader(a.split, neutral, a.allow_test, batch_size=a.batch_size or 64)
        before=sha(cp_path);m.requires_grad_(False)
        r,arrays=evaluate(m,batches,a.device,neutral,True)
        a.output.mkdir(parents=True);save(a.output/'metrics.json',r);np.savez_compressed(a.output/'predictions.npz',**arrays)
        if sha(cp_path)!=before:raise ValueError('Checkpoint changed during evaluation')
        provenance = dict(model=a.model,best_epoch=cp['epoch'],selection='VAL5 Commodity Macro MAE',split=a.split,
            checkpoint_sha256=before,source_hashes=runtime_hashes(),checkpoint_unchanged=True,TEST_exploratory=a.split=='test')
        if panel_metadata is not None:
            provenance.update(panel=panel_metadata, data_dir=str(panel.directory))
        save(a.output/'provenance.json',provenance)
    elif a.command=='train':
        from cmgm_c4.training.train import train
        try:
            panel = training_panel(a, root)
            if not a.execute:
                if panel is None:
                    return subprocess.call([sys.executable,'-m','pytest','-q',str(root/'tests')],cwd=root)
                neutral = a.model.startswith('baselines/')
                train_data = panel.dataset('train', neutral)
                val_data = panel.dataset('val', neutral)
                print('Training panel:', panel.directory)
                print('TRAIN origins:', len(train_data), '| VAL origins:', len(val_data))
                print('Model dimensions:', panel.shape)
                print('Targets:', ', '.join(panel.targets))
                print('TRAIN/VAL SHA-256:', panel.training_audit()['dataset_sha256'])
                return
        except (ValueError, OSError, KeyError) as error:
            t.exit(1, f'{error}\n')
        batch_size = a.batch_size
        if panel is not None and batch_size is None and a.data_dir is None:
            saved_config = a.output / 'config.json'
            if a.resume and saved_config.is_file():
                batch_size = read(saved_config)['protocol']['batch_size']
            elif not a.model.startswith('baselines/'):
                # Keep the domestic batch size when the default is a MarketPanel.
                batch_size = read(root/'configs/project.json')['train']['batch_size']
        train(a.model,a.output,a.device,a.resume,lr=a.lr,weight_decay=a.weight_decay,seed=a.seed,
              data_dir=panel.directory if panel else None,batch_size=batch_size,max_epochs=a.max_epochs)
    else:
        from cmgm_c4.reporting import summarize
        summarize(a.output,a.runs_dir)

