"""Read the Model Cache snapshot into the OS page cache while ComfyUI boots.

ComfyUI loads safetensors through mmap and pulls pages in as layers are
first touched. On Runpod's Model Cache disk that runs at 1-2 GB/s, so a cold
start spent ~30 s with the GPU idle, waiting for weights (GenBench,
2026-12-02: GPU memory grew 1-2 GB/s at single-digit utilization). The same
disk delivers ~27 GB/s to 16 parallel readers, so reading every file once up
front — on a background thread, overlapped with ComfyUI's ~8 s boot — leaves
ComfyUI's mmap reads hitting RAM instead of disk.

Best effort: never raises, skips itself when the files would not fit in
available memory (prefetched pages would just evict each other).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

logger = logging.getLogger("minimax-h3-comfy")

READ_SIZE = 8 * 2**20
CHUNK = 256 * 2**20
MAX_RAM_FRACTION = 0.7


def _mem_available() -> int | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def model_files(snapshot_root: str, subdirs) -> list[str]:
    files, seen = [], set()
    for sub in subdirs:
        d = Path(snapshot_root) / sub
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            real = os.path.realpath(p)
            if real not in seen and os.path.isfile(real):
                seen.add(real)
                files.append(real)
    return files


def _read_range(path: str, offset: int, length: int) -> int:
    done = 0
    fd = os.open(path, os.O_RDONLY)
    try:
        while done < length:
            b = os.pread(fd, min(READ_SIZE, length - done), offset + done)
            if not b:
                break
            done += len(b)
    finally:
        os.close(fd)
    return done


def prefetch(files: list[str], threads: int) -> dict:
    tasks = []
    for f in files:
        size = os.path.getsize(f)
        tasks += [(f, off, min(CHUNK, size - off)) for off in range(0, size, CHUNK)]
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        total = sum(ex.map(lambda t: _read_range(*t), tasks))
    sec = time.monotonic() - start
    return {"files": len(files), "gb": round(total / 2**30, 1), "sec": round(sec, 1),
            "gb_per_s": round(total / 2**30 / sec, 1) if sec > 0 else None}


def start(snapshot_root: str, subdirs, threads: int) -> threading.Thread | None:
    """Start prefetching on a daemon thread. Returns the thread, or None if skipped."""
    try:
        files = model_files(snapshot_root, subdirs)
        total = sum(os.path.getsize(f) for f in files)
        avail = _mem_available()
        if avail is not None and total > avail * MAX_RAM_FRACTION:
            logger.warning("Prefetch skipped: %.1f GB of weights vs %.1f GB available RAM",
                           total / 2**30, avail / 2**30)
            return None
    except OSError as e:
        logger.warning("Prefetch skipped: %s", e)
        return None

    def run():
        try:
            r = prefetch(files, threads)
            logger.info("Prefetched %d files (%.1f GB) into page cache in %.1f s (%.1f GB/s)",
                        r["files"], r["gb"], r["sec"], r["gb_per_s"] or 0)
        except Exception:  # noqa: BLE001  best effort; ComfyUI still loads from disk
            logger.exception("Prefetch failed")

    t = threading.Thread(target=run, name="model-prefetch", daemon=True)
    t.start()
    return t
