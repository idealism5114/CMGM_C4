"""Wait for enough free NVIDIA GPU memory, then start or resume ST."""

import argparse
import csv
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
POLL_SECONDS = 60
MIN_FREE_MEMORY_MIB = 16 * 1024


def query(option):
    result = subprocess.run(['nvidia-smi', option, '--format=csv,noheader,nounits'],
                            check=True, capture_output=True, text=True, timeout=10)
    return result.stdout.strip()


def gpu_snapshot():
    cards = list(csv.reader(query('--query-gpu=index,uuid,memory.free').splitlines(),
                            skipinitialspace=True))
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    allowed = [value.strip() for value in mask.split(',') if value.strip()] if mask else []
    visible = {}
    for row in cards:
        index, uuid, memory = (field.strip() for field in row)
        if mask is not None and not any(token == index or uuid.startswith(token) for token in allowed):
            continue
        visible[int(index)] = (uuid, int(memory) if memory.isdecimal() else None)
    if not visible:
        raise ValueError('当前环境没有可供排队的 NVIDIA GPU，请检查 CUDA_VISIBLE_DEVICES。')
    return visible


def eligible_cards(cards):
    return {index: uuid for index, (uuid, free_mib) in cards.items()
            if free_mib is not None and free_mib >= MIN_FREE_MEMORY_MIB}


def lock_available(handle):
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def wait_and_launch(seed_count):
    runs = ROOT / 'runs' / 'st_multiseed'
    locks = runs / '.queue'
    locks.mkdir(parents=True, exist_ok=True)
    output = runs / f'seed{seed_count}'
    report = output / 'REPORT.md'
    with (locks / f'seed{seed_count}.lock').open('a') as job_lock:
        if not lock_available(job_lock):
            print(f'{seed_count} 个 seed 的实验已经在排队或运行。', flush=True)
            return
        if (output / 'COMPLETE.json').is_file() and report.is_file():
            print(report.read_text(encoding='utf-8'), flush=True)
            return
        print(f'已进入等待队列，每 {POLL_SECONDS} 秒检查 GPU。'
              f'同一张卡须连续两次剩余至少 {MIN_FREE_MEMORY_MIB} MiB。', flush=True)
        previous = {}
        while True:
            try:
                cards = gpu_snapshot()
                ready = eligible_cards(cards)
                for index, uuid in sorted(ready.items()):
                    if previous.get(index) != uuid:
                        continue
                    with (locks / f'gpu{index}.lock').open('a') as gpu_lock:
                        if not lock_available(gpu_lock):
                            continue
                        current = gpu_snapshot()
                        if eligible_cards(current).get(index) != uuid:
                            ready.pop(index)
                            continue
                        free_mib = current[index][1]
                        print(f'GPU {index} 剩余 {free_mib} MiB，启动 {seed_count} 个 seed 的实验。', flush=True)
                        os.set_inheritable(job_lock.fileno(), True)
                        os.set_inheritable(gpu_lock.fileno(), True)
                        command = [sys.executable, '-u', str(ROOT / 'tools/run_st_multiseed.py'),
                                   '--seed-count', str(seed_count), '--device', 'cuda:0', '--output', str(output)]
                        os.execve(sys.executable, command, dict(os.environ, CUDA_VISIBLE_DEVICES=uuid))
                previous = ready
                status = '，'.join(f'GPU {index} 剩余 {free_mib} MiB' if free_mib is not None
                                   else f'GPU {index} 剩余显存未知'
                                   for index, (_, free_mib) in sorted(cards.items()))
                print(f'{status}。继续等待。', flush=True)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                previous = {}
                detail = getattr(error, 'stderr', None) or str(error)
                print(f'查询 GPU 失败，稍后重试。{detail.strip()}', flush=True)
            time.sleep(POLL_SECONDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed-count', type=int, choices=range(5, 11), default=5)
    args = parser.parse_args()
    try:
        wait_and_launch(args.seed_count)
    except (OSError, ValueError) as error:
        parser.exit(1, f'无法启动 GPU 排队。{error}\n')


if __name__ == '__main__':
    main()
