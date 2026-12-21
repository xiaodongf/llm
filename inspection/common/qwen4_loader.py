"""Low-memory, bit-exact PyTorch loader for Qwen/Qwen4-35B-A3B-FP8 on 32 GB GPU + 128 GB RAM.

Why a custom FP8 loader?
  Standard `Qwen4MoeForCausalLM.from_pretrained("Qwen/Qwen4-35B-A3B-FP8")` eagerly dequantizes
  all 256 routed experts (32.2 GB FP8 -> 64.4 GB BF16) and the 20.5B Layer-1 Engram table
  (20.5 GB FP8 -> 41.0 GB BF16) into ~111 GB host RAM, risking Linux OOM on a 125 GiB host with
  tight swap.

This loader keeps:
  - All non-expert core modules (5.65 GB) in EXACT UNQUANTIZED BF16 on cuda:0
    (embed_tokens, lm_head, all 40 Hyper-Connections & hyper_connection_mixer, all 30 Gated
    DeltaNet projections, all 10 QSA + sparse indexers, all 40 routers & shared experts,
    and layers.1.ple.{conv1d, key_proj, value_proj}).
  - Routed experts (32.21 GB total) in NATIVE float8_e4m3fn + block-128x128 float32 scale_inv
    (default: layers 0..13 on cuda:0 [~11.3 GB], layers 14..39 on CPU RAM [~20.9 GB]),
    dequantizing ONLY the 8 routed experts active per token on cuda:0 on the fly!
  - Layer-1 Engram table (`layers.1.ple.ple_embedding`, 20.48 GB) in NATIVE float8_e4m3fn
    across its 128 shards on CPU RAM, dequantizing ONLY the looked-up token rows via `weight_scale`.

Resulting footprint: ~17.5 GB GPU VRAM + ~42 GiB host RAM (~54 GiB RAM safety margin),
zero swap pressure, and 100% native PyTorch hookability across every Qwen4 submodule.
"""

from __future__ import annotations

import gc
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(REPO_ROOT / ".env")
_VAULT = os.environ.get("MODEL_VAULT", "/mnt/data2/llm-store")
os.environ.setdefault("HF_HOME", f"{_VAULT}/hf_cache")
os.environ.setdefault("HF_HUB_CACHE", f"{os.environ['HF_HOME']}/hub")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import psutil  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM  # noqa: E402
from transformers.activations import ACT2FN  # noqa: E402

BLOCK_SIZE = 128


def resolve_fp8_snapshot() -> Path:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text())
    m = cfg["models"]["qwen4_fp8"]
    path = snapshot_download(
        repo_id=m["repo_id"],
        revision=m["revision"],
        cache_dir=os.environ["HF_HUB_CACHE"],
        local_files_only=True,
    )
    return Path(path)


def dequant_block_fp8(w_fp8: torch.Tensor, scale_inv: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Block-128x128 FP8 dequantization matching FineGrainedFP8Config(weight_block_size=[128, 128])."""
    s = scale_inv.repeat_interleave(BLOCK_SIZE, dim=-2).repeat_interleave(BLOCK_SIZE, dim=-1)
    s = s[..., : w_fp8.shape[-2], : w_fp8.shape[-1]]
    return (w_fp8.to(torch.float32) * s).to(dtype)


class LazyFP8Experts(nn.Module):
    """Drop-in replacement for Qwen4MoeTextExperts storing weights in native float8_e4m3fn."""

    def __init__(self, config, storage_device: str = "cpu") -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.storage_device = torch.device(storage_device)
        self.act_fn = ACT2FN[config.hidden_act]

        dev = self.storage_device
        n_e = self.num_experts
        h = self.hidden_dim
        inter = self.intermediate_dim
        self.register_buffer("gate_up_w", torch.empty((n_e, 2 * inter, h), dtype=torch.float8_e4m3fn, device=dev))
        self.register_buffer("gate_up_s", torch.empty((n_e, (2 * inter) // BLOCK_SIZE, h // BLOCK_SIZE), dtype=torch.float32, device=dev))
        self.register_buffer("down_w", torch.empty((n_e, h, inter), dtype=torch.float8_e4m3fn, device=dev))
        self.register_buffer("down_s", torch.empty((n_e, h // BLOCK_SIZE, inter // BLOCK_SIZE), dtype=torch.float32, device=dev))

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        compute_dev = hidden_states.device
        compute_dtype = hidden_states.dtype
        final_hidden_states = torch.zeros_like(hidden_states)

        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx_t in expert_hit:
            e = int(expert_idx_t[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current_state = hidden_states[token_idx]

            gu_w = self.gate_up_w[e].to(compute_dev, non_blocking=True)
            gu_s = self.gate_up_s[e].to(compute_dev, non_blocking=True)
            gu_bf16 = dequant_block_fp8(gu_w, gu_s, dtype=compute_dtype)

            gate, up = F.linear(current_state, gu_bf16).chunk(2, dim=-1)
            act = self.act_fn(gate) * up

            dn_w = self.down_w[e].to(compute_dev, non_blocking=True)
            dn_s = self.down_s[e].to(compute_dev, non_blocking=True)
            dn_bf16 = dequant_block_fp8(dn_w, dn_s, dtype=compute_dtype)

            out = F.linear(act, dn_bf16)
            out = out * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

        return final_hidden_states


class FP8ShardedNGramEmbedding(nn.Module):
    """Drop-in replacement for nn.Embedding inside Qwen4MoeTextNGramEmbedding.

    Keeps the 128 FP8 shards (20.48 GB total) on CPU RAM and dequantizes only the looked-up
    rows on the fly using the checkpoint's BF16 `weight_scale`.
    """

    def __init__(self, num_shards: int, shard_rows: int, embed_dim: int) -> None:
        super().__init__()
        self.num_shards = num_shards
        self.shard_rows = shard_rows
        self.embed_dim = embed_dim
        self.shards: list[torch.Tensor] = [
            torch.empty((shard_rows, embed_dim), dtype=torch.float8_e4m3fn, device="cpu")
            for _ in range(num_shards)
        ]
        self.register_buffer("weight_scale", torch.ones((1,), dtype=torch.bfloat16, device="cpu"))
        # Expose `.weight` dummy 1-element CPU tensor so upstream `self.ngram_embedding.weight.device`
        # resolves cleanly to `cpu` without allocating 41 GB.
        self.register_buffer("weight", torch.empty((1,), dtype=torch.bfloat16, device="cpu"))

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        orig_shape = indices.shape
        flat = indices.reshape(-1).to("cpu", dtype=torch.long)
        shard_ids = flat // self.shard_rows
        local_ids = flat % self.shard_rows

        out = torch.empty((flat.shape[0], self.embed_dim), dtype=torch.bfloat16, device="cpu")
        scale = self.weight_scale.to(torch.float32)
        for s_idx in torch.unique(shard_ids).tolist():
            mask = shard_ids == s_idx
            rows_fp8 = self.shards[int(s_idx)][local_ids[mask]]
            out[mask] = (rows_fp8.to(torch.float32) * scale).to(torch.bfloat16)
        return out.view(*orig_shape, self.embed_dim)


def load_qwen4_fp8_for_inspection(
    gpu_expert_layers: int = 14,
    snapshot_dir: Path | None = None,
    verbose: bool = True,
) -> tuple[Qwen4MoeForCausalLM, AutoTokenizer]:
    """Load Qwen/Qwen4-35B-A3B-FP8 as Qwen4MoeForCausalLM for white-box PyTorch inspection.

    Args:
        gpu_expert_layers: Number of initial layers (0..k-1) whose FP8 routed experts reside
            on cuda:0 (~0.805 GB VRAM/layer). Default 14 -> ~17.5 GB total VRAM (~7 GB free
            headroom even with desktop open) and ~42 GiB host RAM (~54 GiB RAM free).
    """
    t0 = time.perf_counter()
    snap = snapshot_dir or resolve_fp8_snapshot()
    tok_dir = snap / "tokenizer-compat" if (snap / "tokenizer-compat").exists() else snap
    tokenizer = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
    if tokenizer.chat_template is None and (tok_dir / "chat_template.jinja").exists():
        tokenizer.chat_template = (tok_dir / "chat_template.jinja").read_text()
    cfg = AutoConfig.from_pretrained(snap, local_files_only=True)
    text_cfg = cfg.text_config
    text_cfg.dtype = torch.bfloat16

    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(text_cfg)

    # Replace routed experts & Layer-1 PLE n-gram embedding with native FP8 low-memory modules
    for i, layer in enumerate(model.model.layers):
        dev = "cuda:0" if i < gpu_expert_layers else "cpu"
        layer.mlp.experts = LazyFP8Experts(text_cfg, storage_device=dev)

    # Read exact shard shape for layers.1.ple.ple_embedding from index
    idx = json.loads((snap / "model.safetensors.index.json").read_text())
    wm: dict[str, str] = idx["weight_map"]

    shard0_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    with safe_open(snap / wm[shard0_key], framework="pt", device="cpu") as f0:
        s0_rows, s0_dim = f0.get_slice(shard0_key).get_shape()
    n_ple_shards = sum(
        1 for k in wm if k.startswith("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_")
    )
    fp8_ple_emb = FP8ShardedNGramEmbedding(n_ple_shards, s0_rows, s0_dim)
    model.model.layers[1].ple.ple_embedding.ngram_embedding = fp8_ple_emb

    # Materialize all remaining non-expert meta parameters/buffers onto cuda:0 (5.65 GB BF16)
    def materialize_non_fp8(mod: nn.Module) -> None:
        if isinstance(mod, (LazyFP8Experts, FP8ShardedNGramEmbedding)):
            return
        for cname, child in mod.named_children():
            materialize_non_fp8(child)
        for pname, p in list(mod.named_parameters(recurse=False)):
            if p.device.type == "meta":
                mod._parameters[pname] = nn.Parameter(
                    torch.empty(p.shape, dtype=torch.bfloat16 if p.is_floating_point() else p.dtype, device="cuda:0"),
                    requires_grad=False,
                )
        for bname, b in list(mod.named_buffers(recurse=False)):
            if b is not None and b.device.type == "meta":
                mod._buffers[bname] = torch.empty(b.shape, dtype=b.dtype, device="cuda:0")

    materialize_non_fp8(model)
    # Recompute rotary inv_freq buffer cleanly on cuda:0
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to("cuda:0")

    # Map safetensors keys -> target tensors shard by shard (minimizing peak RAM)
    expert_re = re.compile(
        r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
    )
    ple_shard_re = re.compile(
        r"^model\.language_model\.layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$"
    )

    param_map = dict(model.named_parameters())
    buffer_map = dict(model.named_buffers())
    inter = text_cfg.moe_intermediate_size
    inter_blk = inter // BLOCK_SIZE

    shards_to_keys: dict[str, list[str]] = {}
    for k, sh in wm.items():
        if k.startswith("model.visual.") or k.startswith("mtp."):
            continue
        shards_to_keys.setdefault(sh, []).append(k)

    loaded_core = 0
    loaded_expert_tensors = 0
    loaded_ple_shards = 0

    for sh_name in sorted(shards_to_keys):
        with safe_open(snap / sh_name, framework="pt", device="cpu") as f:
            for k in shards_to_keys[sh_name]:
                # 1. Layer-1 PLE FP8 shards
                m_ple = ple_shard_re.match(k)
                if m_ple:
                    s_idx = int(m_ple.group(1))
                    fp8_ple_emb.shards[s_idx].copy_(f.get_tensor(k))
                    loaded_ple_shards += 1
                    continue
                if k == "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale":
                    fp8_ple_emb.weight_scale.copy_(f.get_tensor(k))
                    continue

                # 2. Routed experts FP8 weights & scales
                m_exp = expert_re.match(k)
                if m_exp:
                    l_idx = int(m_exp.group(1))
                    e_idx = int(m_exp.group(2))
                    proj = m_exp.group(3)
                    kind = m_exp.group(4)
                    exp_mod: LazyFP8Experts = model.model.layers[l_idx].mlp.experts  # type: ignore[assignment]
                    t = f.get_tensor(k)
                    if proj == "gate_proj":
                        if kind == "weight":
                            exp_mod.gate_up_w[e_idx, :inter].copy_(t)
                        else:
                            exp_mod.gate_up_s[e_idx, :inter_blk].copy_(t)
                    elif proj == "up_proj":
                        if kind == "weight":
                            exp_mod.gate_up_w[e_idx, inter:].copy_(t)
                        else:
                            exp_mod.gate_up_s[e_idx, inter_blk:].copy_(t)
                    else:  # down_proj
                        if kind == "weight":
                            exp_mod.down_w[e_idx].copy_(t)
                        else:
                            exp_mod.down_s[e_idx].copy_(t)
                    loaded_expert_tensors += 1
                    continue

                # 3. Exact BF16 non-expert core tensors (remap model.language_model.* -> model.*)
                dst_key = k.replace("model.language_model.", "model.", 1)
                t = f.get_tensor(k)
                if dst_key in param_map:
                    param_map[dst_key].data.copy_(t.to(param_map[dst_key].dtype))
                    loaded_core += 1
                elif dst_key in buffer_map:
                    buffer_map[dst_key].data.copy_(t.to(buffer_map[dst_key].dtype))
                    loaded_core += 1
                else:
                    raise KeyError(f"Unmapped safetensors key: {k} (mapped -> {dst_key})")

    model.eval()
    gc.collect()
    torch.cuda.empty_cache()

    if verbose:
        dt = time.perf_counter() - t0
        vram_gb = torch.cuda.memory_allocated() / 1e9
        rss_gib = psutil.Process().memory_info().rss / (1024**3)
        print(
            f"[qwen4_loader] Loaded Qwen4-35B-A3B-FP8 in {dt:.1f}s | "
            f"core={loaded_core}, expert_tensors={loaded_expert_tensors}, ple_shards={loaded_ple_shards} | "
            f"GPU={vram_gb:.2f} GB | RSS={rss_gib:.2f} GiB"
        )
    return model, tokenizer
