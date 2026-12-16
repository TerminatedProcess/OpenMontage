"""Vendored from ~/work/services/gpu-gate/clients/gpu_gate.py (keep in sync).

gpu-gate client: hold a GPU lease on a Service Dashboard preset for the length of a `with` block.

    from gpu_gate import gpu_lease
    with gpu_lease("openmontage", "OpenMontage", accept=["ComfyUI", "ComfyUI-Only"]):
        run_comfyui_job()

Blocks until gpu-gate grants the lease (it queues, waits for ComfyUI/InvokeAI work to finish and switches the
preset), heartbeats while the block runs, and releases on exit. stdlib only; copy this file into a project or
put its directory on PYTHONPATH.

Fail-open by default: if gpu-gate isn't running, the block runs without a lease (with a warning), so a caller
never breaks because the gate is down. Pass fail_open=False to raise instead.

Credits: the lease model follows Berth by T-Crypt, https://github.com/T-Crypt/berth (Apache-2.0).
No Berth code is copied.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

DEFAULT_GATE = "http://127.0.0.1:8509"


def gate_url() -> str:
    """Read on every call, so GPU_GATE_URL set after import still counts."""
    return os.environ.get("GPU_GATE_URL", DEFAULT_GATE).rstrip("/")


class GpuGateError(RuntimeError):
    """The lease ended without being granted (error, preempted, expired, cancelled) or the wait timed out."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _call(path: str, body: dict | None = None, method: str | None = None, timeout: float = 10) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(gate_url() + path, data=data, method=method or ("POST" if body is not None else "GET"),
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        try:
            msg = json.load(e).get("error") or str(e)
        except Exception:
            msg = str(e)
        raise GpuGateError(f"gpu-gate {path}: HTTP {e.code}: {msg}", e.code) from None


@contextlib.contextmanager
def gpu_lease(client: str, preset: str, *, accept: list[str] | None = None, note: str = "", keep: bool = False,
              fail_if_busy: bool = False, ttl_s: int = 60, wait_timeout: float = 3600, fail_open: bool = True,
              on_status=None):
    """Hold the GPU on `preset` for the block. `on_status(view)` is called whenever the lease's status/reason changes."""
    body = {"client": client, "preset": preset, "accept": accept or [], "note": note, "keep": keep,
            "fail_if_busy": fail_if_busy, "ttl_s": ttl_s}
    try:
        lease = _call("/lease", body)
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError, GpuGateError) as e:
        # Down, or refusing the request (unknown preset, queue full): either way the gate can't help this call.
        # fail_if_busy's 409 is an answer, not a fault, so it always raises.
        busy = isinstance(e, GpuGateError) and e.status == 409
        if busy or not fail_open:
            raise e if isinstance(e, GpuGateError) else GpuGateError(f"gpu-gate unreachable at {gate_url()}: {e}") from None
        print(f"[gpu-gate] {e}; running without a lease", file=sys.stderr)
        yield None
        return

    lid = lease["id"]
    try:
        last = None
        deadline = time.monotonic() + wait_timeout
        while lease["status"] != "granted":
            if lease["status"] in ("released", "expired", "cancelled", "preempted", "error"):
                raise GpuGateError(f"lease {lease['status']}: {lease.get('error') or lease.get('reason') or ''}".strip())
            key = (lease["status"], lease.get("reason"))
            if key != last:
                last = key
                if on_status:
                    on_status(lease)
                else:
                    print(f"[gpu-gate] {lease['status']}: {lease.get('reason') or ''} (position {lease.get('position')})",
                          file=sys.stderr)
            if time.monotonic() > deadline:
                raise GpuGateError(f"no GPU after {wait_timeout:.0f} s ({lease.get('reason')})")
            time.sleep(2)
            lease = _call(f"/lease/{lid}")  # polling is also the heartbeat while queued

        stop = threading.Event()
        lost: list[str] = []

        def beat() -> None:
            while not stop.wait(max(2, ttl_s / 3)):
                try:
                    _call(f"/lease/{lid}/heartbeat", method="POST")
                except GpuGateError as e:
                    if e.status == 410:  # the lease is over (preempted: someone selected another preset)
                        lost.append(str(e))
                        print(f"[gpu-gate] lease lost while running: {e}", file=sys.stderr)
                        return
                except Exception:
                    pass  # a missed beat is fine; the TTL covers a few

        t = threading.Thread(target=beat, daemon=True)
        t.start()
        try:
            yield lease
        finally:
            stop.set()
            lease["lost"] = lost[0] if lost else None
    finally:
        try:
            _call(f"/lease/{lid}/release", method="POST")
        except Exception:
            pass  # the TTL releases it anyway
