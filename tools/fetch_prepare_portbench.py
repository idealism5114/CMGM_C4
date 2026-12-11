"""Download the pinned PortBench and pysystemtrade files and build the ST panel."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import sys
from time import sleep, time_ns
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/portbench_pysystemtrade"
SOURCES = ("portbench", "pysystemtrade")
HOSTS = {"portbench": "huggingface.co", "pysystemtrade": "raw.githubusercontent.com"}
BLOCK_SIZE = 1024 * 1024
REQUEST_TIMEOUT = 45
DOWNLOAD_ROUNDS = 2


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def matches(path, item):
    if not path.is_file() or path.stat().st_size != item["bytes"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(BLOCK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest() == item["sha256"]


def source_jobs(source, inventory):
    from prepare_portbench_pysystemtrade import is_reference_only

    jobs = {}
    reference_paths = set()
    for name in SOURCES:
        manifest = read_json(source / f"{name.upper()}_DOWNLOAD.json")
        entries = manifest["files"]
        if (manifest["failures"] or manifest["revision"] != inventory[name]["revision"]
                or len(entries) != inventory[name]["files"]):
            raise ValueError(f"下载清单与冻结版本不一致：{name}")
        folder = (source / "raw" / name).resolve()
        for item in entries:
            relative = Path(item["path"])
            path = folder / relative
            url = urlsplit(item["source"])
            if (relative.is_absolute() or ".." in relative.parts
                    or not path.resolve().is_relative_to(folder) or path in jobs
                    or url.scheme != "https" or url.netloc != HOSTS[name]
                    or manifest["revision"] not in url.path.split("/")):
                raise ValueError(f"下载清单包含无效路径或源地址：{item['path']}")
            jobs[path] = item
            if is_reference_only(name, item["path"]):
                reference_paths.add(path)
    return jobs, reference_paths


def requests_for(item):
    source_url = item["source"]
    # A fresh query can avoid an expired cached Hugging Face redirect.
    suffix = ("&" if "?" in source_url else "?") + f"download_retry={time_ns()}"
    source = urlsplit(source_url)
    headers = {"User-Agent": "CMGM-C4/PortBench-ST", "Accept-Encoding": "identity"}
    yield Request(source_url, headers=headers)
    if source.netloc == HOSTS["portbench"]:
        mirror = source_url.replace("https://huggingface.co/", "https://hf-mirror.com/", 1)
        yield Request(mirror, headers=headers)
        yield Request(mirror + suffix, headers=headers)
    elif source.netloc == HOSTS["pysystemtrade"]:
        _, owner, repo, *_ = source.path.split("/")
        blob = f"https://api.github.com/repos/{owner}/{repo}/git/blobs/{item['upstream']}"
        yield Request(blob, headers={**headers, "Accept": "application/vnd.github.raw+json"})
    yield Request(source_url + suffix, headers=headers)


def fetch(path, item):
    if matches(path, item):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    errors = []
    try:
        for request in requests_for(item):
            try:
                digest = hashlib.sha256()
                size = 0
                with urlopen(request, timeout=REQUEST_TIMEOUT) as reply, partial.open("wb") as stream:
                    for chunk in iter(lambda: reply.read(BLOCK_SIZE), b""):
                        size += len(chunk)
                        if size > item["bytes"]:
                            raise ValueError("文件超过清单大小")
                        digest.update(chunk)
                        stream.write(chunk)
                if size != item["bytes"] or digest.hexdigest() != item["sha256"]:
                    raise ValueError("字节数或 SHA-256 与清单不一致")
                partial.replace(path)
                return True
            except (OSError, HTTPException, ValueError) as exc:
                errors.append(f"{urlsplit(request.full_url).hostname} ({exc})")
        raise ValueError(f"{item['path']} 下载失败：{'；'.join(errors)}")
    finally:
        partial.unlink(missing_ok=True)


def fetch_all(jobs, reference_paths=()):
    print(f"正在下载或核验 {len(jobs)} 个冻结源文件。可重复运行此命令补齐缺失文件。", flush=True)
    downloaded = 0
    remaining = jobs
    with ThreadPoolExecutor(max_workers=4) as pool:
        for round_number in range(1, DOWNLOAD_ROUNDS + 1):
            retry = {}
            total = len(remaining)
            pending = {pool.submit(fetch, path, item): (path, item) for path, item in remaining.items()}
            for done, future in enumerate(as_completed(pending), 1):
                try:
                    downloaded += future.result()
                except (OSError, ValueError) as exc:
                    path, item = pending[future]
                    retry[path] = item
                    print(str(exc), file=sys.stderr, flush=True)
                if done % 25 == 0 or done == total:
                    print(f"第 {round_number} 轮 {done}/{total} 已检查，累计新增 {downloaded}，"
                          f"本轮失败 {len(retry)}。", flush=True)
            if not retry:
                return
            remaining = retry
            if round_number < DOWNLOAD_ROUNDS:
                print(f"5 秒后自动重试 {len(remaining)} 个失败文件。", flush=True)
                sleep(5)
    missing_required = remaining.keys() - set(reference_paths)
    if missing_required:
        raise ValueError(f"仍有 {len(missing_required)} 个训练所需文件未能校验。可重跑同一命令继续补齐。")
    print(f"缺少 {len(remaining)} 个参考归档，继续构建训练面板。", flush=True)


def fetch_and_prepare(source, output):
    # Check preprocessing dependencies before spending time on downloads.
    from prepare_portbench_pysystemtrade import build, PROTOCOL
    sys.path.insert(0, str(ROOT / "src"))
    from cmgm_c4.data.panel import MarketPanel

    inventory = read_json(source / "DOWNLOAD_COVERAGE.json")
    jobs, reference_paths = source_jobs(source, inventory)
    locks = source / "raw"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / ".portbench_fetch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("已有下载或预处理进程在运行。") from exc
        if output.exists():
            spec = read_json(output / "protocol.json")
            audit = read_json(output / "AUDIT.json")
            revisions = {name: inventory[name]["revision"] for name in SOURCES}
            if (spec["protocol_id"] != PROTOCOL or spec["source_revisions"] != revisions
                    or audit["status"] != "PASS"
                    or MarketPanel(output).training_audit() != audit["training_audit"]):
                raise ValueError(f"已有面板的协议或指纹不一致，请指定新的 --output：{output}")
            print(f"已通过面板校验：{output}", flush=True)
            return
        fetch_all(jobs, reference_paths)
        print("训练所需源文件齐全，开始构建训练面板。", flush=True)
        build(source, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA, help="含有冻结下载清单的数据目录")
    parser.add_argument("--output", type=Path, help="面板输出目录，默认在数据目录的 processed/v1")
    args = parser.parse_args()
    source = args.source.resolve()
    output = (args.output or source / "processed/v1").resolve()
    try:
        fetch_and_prepare(source, output)
    except (OSError, ValueError, KeyError, ModuleNotFoundError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
