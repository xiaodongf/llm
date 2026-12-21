"""Reusable PyTorch forward-hook helpers for Qwen/Qwen4-35B-A3B white-box inspection."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Iterator

import torch
import torch.nn as nn


@contextmanager
def temporary_hooks(registrations: list[tuple[nn.Module, Callable]]) -> Iterator[None]:
    """Register forward hooks for the duration of a `with` block and always remove them."""
    handles = [mod.register_forward_hook(fn) for mod, fn in registrations]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def exact_logit_lens(model: nn.Module, layer_hidden: torch.Tensor) -> torch.Tensor:
    """Project any 4-stream decoder layer output `(B, S, 8192)` into vocabulary logits.

    Verified directly from Qwen4MoeTextModel.forward (transformers v5.27.1):
    `hyper_connection_mixer` applies `hc_norm` and dynamic 4->1 stream merging directly
    before `lm_head` (there is no separate final RMSNorm).
    """
    with torch.no_grad():
        merged = model.model.hyper_connection_mixer(layer_hidden)
        return model.lm_head(merged)


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Compute linear Centered Kernel Alignment (CKA) between `(N, D)` activation matrices."""
    x = x.float()
    y = y.float()
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    xty = x.T @ y
    xtx = x.T @ x
    yty = y.T @ y
    num = (xty * xty).sum()
    den = torch.sqrt((xtx * xtx).sum() * (yty * yty).sum()).clamp_min(1e-12)
    return float((num / den).item())
