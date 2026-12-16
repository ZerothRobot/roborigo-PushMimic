# Copyright (c) 2026-2027 zh
"""
内容：下载并校验 G1 仿真模型及网格。
用法：python -m pushmimic.g1.assets
"""
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".assets/g1"
XML = Path(os.environ.get("G1_XML") or CACHE / "g1_23dof.xml").expanduser()
REVISION = "1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d"
URL = f"https://raw.githubusercontent.com/unitreerobotics/unitree_mujoco/{REVISION}/unitree_robots/g1"


def fetch(line):
    digest, name = line.split()
    path = CACHE / name
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urlopen(f"{URL}/{name}", timeout=30) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise OSError(f"Checksum mismatch: {name}")
            break
        except OSError as exc:
            if attempt == 2:
                raise RuntimeError(f"Cannot fetch {name}. Check your connection or set G1_XML.") from exc
            time.sleep(2**attempt)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)


def prepare():
    if os.environ.get("G1_XML"):
        if not XML.is_file():
            raise FileNotFoundError(f"Invalid G1_XML: {XML}")
        print(f"Using custom G1 model: {XML}")
        return
    lines = (ROOT / "configs/g1.sha256").read_text().splitlines()
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, lines))
    print(f"Verified {len(lines)} G1 assets.")


if __name__ == "__main__":
    prepare()
