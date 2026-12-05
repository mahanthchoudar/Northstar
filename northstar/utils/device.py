"""Hardware detection and device selection.

The platform targets Apple Silicon first: CUDA is never assumed, CPU always
works, and MPS is used only when a micro-benchmark shows it actually helps.
For the small MLPs used here MPS frequently loses to the CPU because of kernel
launch overhead, so the choice is measured rather than guessed.
"""

from __future__ import annotations

import logging
import os
import platform
import subprocess
import time
from typing import Dict, Optional

import torch


def hardware_summary() -> Dict[str, object]:
    """Best-effort description of the machine, used in logs and benchmarks."""
    info: Dict[str, object] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cpu_count": os.cpu_count(),
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        info["cuda_device"] = torch.cuda.get_device_name(0)
    if platform.system() == "Darwin":
        for key, command in (
            ("cpu_brand", ["sysctl", "-n", "machdep.cpu.brand_string"]),
            ("memory_gb", ["sysctl", "-n", "hw.memsize"]),
        ):
            try:
                out = subprocess.run(command, capture_output=True, text=True, timeout=5)
                if out.returncode == 0:
                    value = out.stdout.strip()
                    info[key] = round(int(value) / (1024**3), 1) if key == "memory_gb" else value
            except Exception:  # pragma: no cover - non-macOS or restricted env
                pass
    return info


def set_torch_threads(threads: int) -> None:
    """Pin torch intra-op threads (0 leaves torch's default)."""
    if threads and threads > 0:
        torch.set_num_threads(int(threads))


def _microbenchmark(device: str, obs_dim: int, hidden, num_actions: int,
                    batch: int = 512, iters: int = 30) -> float:
    """Measure policy forward+backward throughput in samples/second."""
    from northstar.rl.policy import ActorCritic  # local import keeps deps light

    dev = torch.device(device)
    torch.manual_seed(0)
    model = ActorCritic(obs_dim, num_actions, list(hidden)).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    obs = torch.randn(batch, obs_dim, device=dev)
    actions = torch.randint(0, num_actions, (batch,), device=dev)

    def one_step() -> None:
        logp, _, value = model.evaluate_actions(obs, actions)
        loss = -logp.mean() + 0.5 * (value**2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    for _ in range(5):  # warm-up (kernel compilation / cache warm)
        one_step()
    _sync(device)
    start = time.perf_counter()
    for _ in range(iters):
        one_step()
    _sync(device)
    elapsed = time.perf_counter() - start
    return (batch * iters) / elapsed if elapsed > 0 else 0.0


def _sync(device: str) -> None:
    if device == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def resolve_device(
    preference: str = "auto",
    obs_dim: int = 35,
    hidden=(128, 128),
    num_actions: int = 4,
    benchmark: bool = True,
    logger: Optional[logging.Logger] = None,
) -> str:
    """Pick a torch device, validating availability of an explicit request."""
    log = logger or logging.getLogger("northstar.device")
    preference = (preference or "auto").lower()

    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device 'cuda' requested but CUDA is not available")
        return "cuda"
    if preference == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("device 'mps' requested but the MPS backend is not available")
        return "mps"
    if preference == "cpu":
        return "cpu"

    # auto
    if torch.cuda.is_available():
        log.info("auto device: CUDA is available, using cuda")
        return "cuda"
    if torch.backends.mps.is_available():
        if not benchmark:
            log.info("auto device: MPS available (benchmark disabled), using mps")
            return "mps"
        cpu_rate = _microbenchmark("cpu", obs_dim, hidden, num_actions)
        mps_rate = _microbenchmark("mps", obs_dim, hidden, num_actions)
        log.info(
            "auto device benchmark: cpu=%.0f samples/s  mps=%.0f samples/s", cpu_rate, mps_rate
        )
        if mps_rate > cpu_rate * 1.1:
            log.info("auto device: selecting mps")
            return "mps"
        log.info("auto device: selecting cpu (MPS not beneficial for this network size)")
        return "cpu"
    log.info("auto device: using cpu")
    return "cpu"
