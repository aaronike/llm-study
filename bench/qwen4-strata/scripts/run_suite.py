#!/usr/bin/env python3
"""Run a sequence of Strata Qwen4 server configurations and benchmark cases.

For each profile in the plan this script:
  1. stops stale benchmark processes and checks that port 18080 is free;
  2. starts serve/server.py directly with the profile's run config;
  3. waits for /health and sends one ignored warm-up request;
  4. runs the configured prompt-length cases one at a time, saving after each;
  5. stops the server and waits for GPU memory to be released.

The script is launched outside the DSH sandbox when needed because the server
uses pipes to talk to the CUDA engine.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import psutil
import requests

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import bench_client as bc  # noqa: E402

TERMINAL = ROOT / "strata" / "terminal" / "0.1.76"
ENGINE_DIR = ROOT / "strata" / "engines" / "q4-lite-0.1.76"
ENGINE_EXE = ENGINE_DIR / "strata.exe"
PYTHON = TERMINAL / "python" / "python.exe"
SERVER_PY = TERMINAL / "serve" / "server.py"
BASE_URL = "http://127.0.0.1:18080"


def server_env() -> dict[str, str]:
    env = os.environ.copy()
    env["STRATA_DATA_DIR"] = str(ROOT / "strata-data")
    env["LOCALAPPDATA"] = str(ROOT / "localappdata")
    env["PYTHONUTF8"] = "1"
    return env


def port_free(port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError:
        return False
    finally:
        sock.close()
    return True


def gpu_used_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            timeout=15,
            text=True,
        ).strip().splitlines()
        return int(out[0].strip())
    except Exception:
        return None


def process_table():
    rows = []
    for proc in psutil.process_iter(["pid", "name", "exe", "cmdline"]):
        try:
            rows.append(
                {
                    "pid": proc.pid,
                    "name": proc.info.get("name") or "",
                    "exe": proc.info.get("exe") or "",
                    "cmdline": list(proc.info.get("cmdline") or []),
                    "cmd": " ".join(proc.info.get("cmdline") or []),
                }
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return rows


def is_benchmark_process(row: dict) -> bool:
    name = (row["name"] or "").lower()
    exe = os.path.normcase(row["exe"] or "")
    cmd = row["cmd"] or ""
    engine = os.path.normcase(str(ENGINE_EXE))
    if name.startswith("strata") and exe == engine:
        return True
    if "serve\\server.py" in cmd.lower() or "serve/server.py" in cmd.lower():
        return "results\\configs" in cmd.lower() or "results/configs" in cmd.lower() or rows_is_ours(row)
    return False


def rows_is_ours(row: dict) -> bool:
    """A fallback marker for a server launched by this benchmark suite."""
    cmd = row["cmd"] or ""
    return "results\\runs" in cmd.lower() or "results/runs" in cmd.lower()


def stop_benchmark_processes(verbose: bool = True) -> list[dict]:
    killed = []
    for row in process_table():
        if not is_benchmark_process(row):
            continue
        try:
            proc = psutil.Process(row["pid"])
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except psutil.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=8)
            killed.append({"pid": row["pid"], "name": row["name"], "cmd": row["cmd"][:500]})
        except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
            if verbose:
                print(f"cleanup skip pid={row['pid']}: {exc}", flush=True)
    if killed and verbose:
        print(f"stopped {len(killed)} Strata benchmark process(es)", flush=True)
    return killed


def wait_port_free(port: int, timeout: float = 30.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if port_free(port):
            return True
        stop_benchmark_processes(verbose=False)
        time.sleep(1.0)
    return port_free(port)


def wait_gpu_released(baseline_mib: int | None, timeout: float = 90.0) -> int | None:
    target = 2800 if baseline_mib is None else max(2800, baseline_mib + 700)
    deadline = time.time() + timeout
    used = gpu_used_mib()
    while time.time() < deadline:
        if used is not None and used <= target:
            return used
        time.sleep(2.0)
        used = gpu_used_mib()
    return used


def start_server(config_path: Path, server_log: Path) -> tuple[subprocess.Popen, object, dict]:
    server_log.parent.mkdir(parents=True, exist_ok=True)
    log_handle = open(server_log, "w", encoding="utf-8", errors="replace")
    cmd = [
        str(PYTHON),
        str(SERVER_PY),
        "--engine",
        "strata",
        "--config",
        str(config_path),
        "--host",
        "127.0.0.1",
        "--port",
        "18080",
        "--parallel",
        "1",
        "--offline",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(TERMINAL),
        env=server_env(),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
    )
    return proc, log_handle, {"cmd": cmd, "server_log": str(server_log)}


def wait_ready(proc: subprocess.Popen, timeout: float, server_log: Path) -> dict:
    started = time.time()
    deadline = started + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = ""
            try:
                tail = server_log.read_text(encoding="utf-8", errors="replace")[-4000:]
            except OSError:
                pass
            raise RuntimeError(f"server exited with code {proc.returncode}\n{tail}")
        try:
            response = requests.get(BASE_URL + "/health", timeout=2.0)
            if response.status_code == 200:
                data = response.json()
                if data.get("loaded"):
                    return {"seconds": round(time.time() - started, 1), **data}
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"server was not ready within {timeout:.0f}s")


def query_json(path: str) -> dict | list | None:
    try:
        response = requests.get(BASE_URL + path, timeout=5.0)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return None


def stop_server(proc: subprocess.Popen, log_handle, baseline_mib: int | None) -> dict:
    info = {}
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=20)
    except Exception as exc:  # noqa: BLE001
        info["stop_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            log_handle.close()
        except Exception:
            pass
    time.sleep(2.0)
    info["cleanup_killed"] = stop_benchmark_processes(verbose=True)
    info["port_free"] = wait_port_free(18080, timeout=30.0)
    used = wait_gpu_released(baseline_mib)
    info["gpu_used_mib_after"] = used
    return info


def run_profile(profile: dict, run_id: str, tokenizer, baseline_mib: int | None, results_dir: Path) -> dict:
    name = str(profile["name"])
    config_path = Path(profile["config"])
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config_path = config_path.resolve()
    server_log = Path(profile["server_log"])
    if not server_log.is_absolute():
        server_log = ROOT / server_log
    server_log = server_log.resolve()
    out_path = results_dir / f"{name}.json"
    timeout = float(profile.get("startup_timeout_s", 900))

    print(f"\n=== PROFILE {name} ===", flush=True)
    print(f"config: {config_path}", flush=True)
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    engine_log = Path(config["log"]).resolve()
    # clean the previous engine log so the profile's log is exactly this run
    try:
        if engine_log.exists():
            engine_log.unlink()
    except OSError as exc:
        print(f"warning: could not remove old engine log: {exc}", flush=True)
    model = config["model_name"]
    record: dict = {
        "schema_version": 1,
        "run_id": run_id,
        "profile": name,
        "config_path": str(config_path),
        "server_log": str(server_log),
        "engine_log": str(engine_log),
        "model": model,
        "status": "starting",
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "cases": [],
    }
    out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not wait_port_free(18080):
        record["status"] = "error"
        record["error"] = "port 18080 is still occupied by another process"
        out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return record

    proc = log_handle = None
    try:
        proc, log_handle, launch = start_server(config_path, server_log)
        record["launch"] = launch
        health = wait_ready(proc, timeout, server_log)
        record["health"] = health
        record["status"] = "running"
        record["startup_seconds"] = health["seconds"]
        print(
            f"ready in {health['seconds']}s, max_context={health.get('max_context')}, "
            f"model={health.get('model')}",
            flush=True,
        )
        record["models"] = query_json("/v1/models")
        record["props"] = query_json("/props")

        # One ignored warm-up request: absorbs first-call state in the engine and server.
        warmup_case = {"label": f"warmup-{name}", "short": True, "max_tokens": 8}
        warm_text, warm_meta = bc.build_user_content(tokenizer, warmup_case, run_id)
        record["warmup"] = bc.send_case(
            base_url=BASE_URL,
            model=model,
            text=warm_text,
            max_tokens=8,
            temperature=0.7,
            top_p=0.9,
            timeout=120,
            engine_log=None,
            case_meta=warm_meta,
            label=f"warmup-{name}",
            warmup=True,
        )
        print(
            "warmup decode="
            f"{(record['warmup'].get('timings') or {}).get('predicted_per_second')} tok/s",
            flush=True,
        )

        cases = list(profile.get("cases") or [])

        def on_result(result: dict) -> None:
            record["cases"].append(result)
            out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        bc.run_cases(
            base_url=BASE_URL,
            model=model,
            cases=cases,
            tokenizer=tokenizer,
            engine_log=engine_log,
            run_id=run_id,
            timeout=float(profile.get("request_timeout_s", 1800)),
            temperature=float(profile.get("temperature", 0.7)),
            top_p=float(profile.get("top_p", 0.9)),
            on_result=on_result,
        )
        record["status"] = "completed"
    except Exception as exc:  # noqa: BLE001 - keep the profile record and error
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        try:
            record["server_log_tail"] = server_log.read_text(
                encoding="utf-8", errors="replace"
            )[-6000:]
        except OSError:
            pass
        print(f"PROFILE ERROR: {record['error']}", flush=True)
    finally:
        if proc is not None:
            record["shutdown"] = stop_server(proc, log_handle, baseline_mib)
        record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        failed = [c for c in record.get("cases", []) if "error" in c or "error_body" in c]
        if failed:
            record["status"] = "completed_with_errors"
        print(
            f"=== PROFILE {name} {record['status']} | cases={len(record.get('cases', []))} "
            f"failed={len(failed)} | {out_path} ===",
            flush=True,
        )
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--only", nargs="*", help="optional profile names to run")
    parser.add_argument("--keep-going", action="store_true", default=True)
    args = parser.parse_args()

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8-sig"))
    run_id = str(plan.get("run_id") or time.strftime("suite-%Y%m%d-%H%M%S"))
    results_dir = ROOT / "results" / "runs" / run_id
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"suite run_id={run_id}; results={results_dir}", flush=True)
    stop_benchmark_processes(verbose=True)
    wait_port_free(18080)
    baseline_mib = gpu_used_mib()
    print(f"GPU memory before first profile: {baseline_mib} MiB", flush=True)
    tokenizer = bc.load_tokenizer()
    if tokenizer is None:
        raise SystemExit(
            "tokenizer is not available; install tokenizers in scripts/pylib and fetch "
            "models/qwen4_tokenizer/tokenizer.json"
        )

    profiles = list(plan.get("profiles") or [])
    if args.only:
        wanted = {x.lower() for x in args.only}
        profiles = [p for p in profiles if str(p["name"]).lower() in wanted]

    summary = {
        "schema_version": 1,
        "run_id": run_id,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "results_dir": str(results_dir),
        "profiles": [],
    }
    for profile in profiles:
        record = run_profile(profile, run_id, tokenizer, baseline_mib, results_dir)
        summary["profiles"].append(
            {
                "name": record.get("profile"),
                "status": record.get("status"),
                "config": record.get("config_path"),
                "result": str(results_dir / f"{record.get('profile')}.json"),
                "engine_log": record.get("engine_log"),
                "startup_seconds": record.get("startup_seconds"),
                "error": record.get("error"),
            }
        )
        (results_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        time.sleep(2.0)

    stop_benchmark_processes(verbose=True)
    summary["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    summary["gpu_used_mib_baseline"] = baseline_mib
    (results_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("suite finished", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
