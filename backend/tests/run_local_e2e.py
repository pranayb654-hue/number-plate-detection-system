from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import psutil


ROOT = Path(__file__).resolve().parent.parent.parent
FRONTEND_DIR = ROOT / "frontend"
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"


def wait_for_url(url: str, timeout: float = 45.0) -> dict | str:
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                if resp.status == 200:
                    raw = resp.read().decode("utf-8", errors="replace")
                    try:
                        return json.loads(raw)
                    except json.JSONDecodeError:
                        return raw
        except Exception as exc:
            last_err = exc
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for {url}: {last_err}")


def main() -> None:
    tmp_dir = Path(tempfile.gettempdir())
    before_tmp = {p.name for p in tmp_dir.iterdir()}

    env_be = os.environ.copy()
    env_be["PYTHONPATH"] = str(ROOT)
    env_fe = os.environ.copy()
    env_fe["NEXT_PUBLIC_API_URL"] = "http://127.0.0.1:8000"

    be_proc = subprocess.Popen(
        [str(VENV_PYTHON), "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(ROOT),
        env=env_be,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    fe_proc = subprocess.Popen(
        ["cmd.exe", "/c", "npm.cmd", "run", "start", "--", "-p", "3000"],
        cwd=str(FRONTEND_DIR),
        env=env_fe,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    try:
        health = wait_for_url("http://127.0.0.1:8000/health", timeout=45.0)
        assert isinstance(health, dict), "Unexpected health payload"
        assert health.get("tesseract_available") is True, f"Tesseract unavailable: {health}"
        assert health.get("yolo_onnx_available") is True, f"YOLO ONNX unavailable: {health}"
        assert "CPUExecutionProvider" in (health.get("onnx_providers") or []), f"Missing CPU provider: {health}"

        wait_for_url("http://127.0.0.1:3000", timeout=45.0)

        p_be = psutil.Process(be_proc.pid)
        rss_before_mb = round((p_be.memory_info().rss + sum(c.memory_info().rss for c in p_be.children(recursive=True))) / (1024 * 1024), 1)
        print("[E2E] Health OK:", json.dumps(health), flush=True)
        print(f"[E2E] Backend idle RSS: {rss_before_mb} MB", flush=True)

        e2e = subprocess.run(
            ["node", "e2e_verify.mjs"],
            cwd=str(FRONTEND_DIR),
            env={**os.environ, "E2E_URL": "http://127.0.0.1:3000"},
            capture_output=True,
            text=True,
            timeout=180,
        )
        print(e2e.stdout, flush=True)
        if e2e.returncode != 0:
            print(e2e.stderr, file=sys.stderr, flush=True)
            raise RuntimeError(f"Playwright E2E failed with code {e2e.returncode}")

        rss_after_mb = round((p_be.memory_info().rss + sum(c.memory_info().rss for c in p_be.children(recursive=True))) / (1024 * 1024), 1)
        after_tmp = {p.name for p in tmp_dir.iterdir()}
        new_anpr_tmp = [n for n in (after_tmp - before_tmp) if "tess" in n.lower() or "anpr" in n.lower() or "plate" in n.lower()]
        print(json.dumps({
            "backend_rss_idle_mb": rss_before_mb,
            "backend_rss_after_e2e_mb": rss_after_mb,
            "leftover_temp_files": new_anpr_tmp,
        }, indent=2), flush=True)
    finally:
        for proc in (fe_proc, be_proc):
            try:
                parent = psutil.Process(proc.pid)
                for child in parent.children(recursive=True):
                    child.kill()
                parent.kill()
            except Exception:
                pass


if __name__ == "__main__":
    main()
