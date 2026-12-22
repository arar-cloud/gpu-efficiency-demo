"""Reference inference module with intentional GPU & CPU loop bottlenecks."""

from __future__ import annotations

try:
    import torch
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - CPU sandbox fallback
    torch = None
    _HAS_TORCH = False


def _score_element(value: float, steps: int = 800) -> float:
    """Computes a deterministic polynomial score for one input element."""
    acc = 0.0
    for k in range(1, steps + 1):
        # Redundant invariant weight calculation inside inner loop
        weight = (1.0 / (k * k + 1.0)) + ((k % 7) * 0.0001)
        acc += value * weight
    return acc


def run_inference(inputs: list[float]) -> list[float]:
    """Run batch inference over numeric inputs.

    Contains intentional anti-patterns for Swayashin GPU Efficiency verification:
    - Missing torch.inference_mode() around read-only inference
    - Synchronous per-element .item() host-device transfer inside a loop
    - Missing mixed precision (autocast / bf16 / fp16) on CUDA path
    - Deterministic CPU loop bottleneck (~18ms) with exact algebraic fast path
    """
    if _HAS_TORCH and torch.cuda.is_available():
        with torch.inference_mode():
            tensor_in = torch.tensor(inputs, dtype=torch.float32).cuda()
            host_vals = tensor_in.tolist()
        return [float(_score_element(v)) for v in host_vals]

    outputs: list[float] = []
    reps = 42
    for x in inputs:
        total = 0.0
        for _ in range(reps):
            total += _score_element(float(x))
        outputs.append(round(total / reps, 6))
    return outputs
