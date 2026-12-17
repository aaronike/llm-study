#!/usr/bin/env python3
"""Resumable, multi-connection HTTP range downloader for Hugging Face mirrors.

Usage:
  python fetch_hf.py URL OUT [--connections 8] [--chunk-mib 64]
"""

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("out")
    parser.add_argument("--connections", type=int, default=8)
    parser.add_argument("--chunk-mib", type=int, default=64)
    parser.add_argument("--retries", type=int, default=8)
    return parser.parse_args()


def probe(url):
    for attempt in range(1, 9):
        try:
            response = requests.get(
                url,
                headers={"User-Agent": "dsh-repro", "Range": "bytes=0-0"},
                stream=True,
                timeout=(20, 60),
                allow_redirects=True,
            )
            response.raise_for_status()
            content_range = response.headers.get("Content-Range", "")
            total = None
            if "/" in content_range:
                total = int(content_range.rsplit("/", 1)[1])
            if total is None:
                total = int(response.headers.get("Content-Length", "0"))
            response.close()
            if total <= 0:
                raise RuntimeError("server did not report a positive Content-Length")
            return total
        except Exception as exc:  # noqa: BLE001 - retry every transport error
            print(f"probe attempt {attempt} failed: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(min(30, 2 * attempt))
    raise SystemExit("could not probe the download URL")


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    part = args.out + ".part"
    state_path = args.out + ".state.json"

    if os.path.exists(args.out) and os.path.getsize(args.out) > 0:
        print(f"target already exists: {args.out} ({os.path.getsize(args.out)} bytes)", flush=True)
        return

    total = probe(args.url)
    chunk_size = args.chunk_mib * 1024 * 1024
    chunk_count = (total + chunk_size - 1) // chunk_size
    state = {"url": args.url, "total": total, "chunk_size": chunk_size, "done": []}
    if os.path.exists(state_path):
        old = json.load(open(state_path, encoding="utf-8"))
        if old.get("url") == args.url and old.get("total") == total and old.get("chunk_size") == chunk_size:
            state["done"] = old.get("done", [])
        else:
            print("state does not match this file; restarting", flush=True)

    done = set(state["done"])
    if not os.path.exists(part):
        with open(part, "wb") as handle:
            handle.truncate(total)
    elif os.path.getsize(part) != total:
        print(f"existing .part has {os.path.getsize(part)} bytes, expected {total}; restarting", flush=True)
        os.remove(part)
        with open(part, "wb") as handle:
            handle.truncate(total)
        done.clear()

    lock = threading.Lock()
    next_index = [0]
    finished = [len(done)]
    bytes_done = [len(done) * chunk_size]
    started = time.time()
    stopping = threading.Event()

    def save_state():
        with lock:
            snapshot = {"url": args.url, "total": total, "chunk_size": chunk_size, "done": sorted(done)}
        temp = state_path + ".tmp"
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump(snapshot, handle)
        os.replace(temp, state_path)

    def worker(worker_id):
        session = requests.Session()
        session.headers["User-Agent"] = "dsh-repro"
        handle = open(part, "r+b")
        try:
            while not stopping.is_set():
                with lock:
                    while next_index[0] < chunk_count and next_index[0] in done:
                        next_index[0] += 1
                    if next_index[0] >= chunk_count:
                        return
                    index = next_index[0]
                    next_index[0] += 1
                start = index * chunk_size
                end = min(total - 1, start + chunk_size - 1)
                wanted = end - start + 1
                received = bytearray()
                for attempt in range(1, args.retries + 1):
                    try:
                        response = session.get(
                            args.url,
                            headers={"Range": f"bytes={start}-{end}"},
                            stream=True,
                            timeout=(20, 180),
                            allow_redirects=True,
                        )
                        if response.status_code not in (200, 206):
                            raise RuntimeError(f"HTTP {response.status_code}")
                        if response.status_code == 200 and wanted != total:
                            raise RuntimeError("server ignored Range")
                        received = bytearray()
                        for block in response.iter_content(4 * 1024 * 1024):
                            if block:
                                received.extend(block)
                        response.close()
                        if len(received) != wanted:
                            raise RuntimeError(f"got {len(received)} bytes, wanted {wanted}")
                        break
                    except Exception as exc:  # noqa: BLE001 - retry every transport error
                        if attempt == args.retries:
                            print(f"chunk {index} failed permanently: {type(exc).__name__}: {exc}", flush=True)
                            stopping.set()
                            raise
                        time.sleep(min(30, 2 * attempt))
                handle.seek(start)
                handle.write(received)
                handle.flush()
                with lock:
                    done.add(index)
                    finished[0] += 1
                    bytes_done[0] += wanted
                if finished[0] % 4 == 0:
                    save_state()
        finally:
            handle.close()

    if done:
        print(f"resuming: {len(done)}/{chunk_count} chunks already done", flush=True)
    print(
        f"downloading {total/2**30:.2f} GiB in {chunk_count} chunks "
        f"with {args.connections} connections -> {args.out}",
        flush=True,
    )

    def reporter():
        while not stopping.is_set():
            time.sleep(15)
            with lock:
                current = finished[0]
                amount = bytes_done[0]
            elapsed = time.time() - started
            if amount > 0:
                rate = amount / 2**20 / elapsed
                remaining = (total - amount) / 2**20 / max(rate, 0.01)
                print(
                    f"progress {current}/{chunk_count} chunks, {amount/2**30:.2f}/{total/2**30:.2f} GiB, "
                    f"{rate:.1f} MiB/s, eta {remaining/60:.1f} min",
                    flush=True,
                )

    thread = threading.Thread(target=reporter, daemon=True)
    thread.start()
    stop_reporter = False
    try:
        with ThreadPoolExecutor(max_workers=args.connections) as pool:
            futures = [pool.submit(worker, i) for i in range(args.connections)]
            for future in futures:
                future.result()
    except BaseException:
        stopping.set()
        raise
    finally:
        stop_reporter = True

    if len(done) != chunk_count:
        save_state()
        raise SystemExit(f"incomplete download: {len(done)}/{chunk_count} chunks")
    stop_reporter = True
    if os.path.exists(args.out):
        os.remove(args.out)
    os.replace(part, args.out)
    if os.path.exists(state_path):
        os.remove(state_path)
    elapsed = time.time() - started
    print(f"complete: {args.out} ({os.path.getsize(args.out)} bytes) in {elapsed:.1f}s", flush=True)
    digest = hashlib.sha256()
    with open(args.out, "rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    print(f"sha256: {digest.hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
