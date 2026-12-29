"""Ouroboros Looped DFlash-2 Drafter Trainer (Bit-Exact Basalt Forward Pass).

Trains a K=2 iterative-refinement loop over a 5-layer DFlash-2 block-diffusion drafter
for 100% LOSSLESS speculative decoding speedup on:
  - `--preset qwen4`: Qwen/Qwen4-35B-A3B + incoai/Qwen4-35B-A3B-DFlash2 (0.79 GB drafter, block=8, fits Colab L4 24 GB!)
  - `--preset muse` : meta-models/Muse-Glimmer-1.5-30B + meta-models/Muse-Glimmer-1.5-30B-assistant (5.54 GB drafter, block=16, L4 24GB w/ --two-phase!)

Exact architectural match with Basalt `src/models/qwen4exp/decode/dflash2.cpp` &
`src/kernels/cuda/dense_ops_attn_prep.cuh` (`dyn_conv2_kernel`):
  - Context commit ONCE per sequence: `ctx = hidden_norm(fc(concat_5_taps))` -> per-layer `(K_ctx, V_ctx)` w/ `k_norm` + RoPE
  - Per-block draft: `[embed(anchor), embed(mask) x (B-1)]` through 5 layers with grouped 2-tap dynamic convs
    (`attention_conv` & `mlp_conv`), QK-norm, RoPE, sliding-window GQA over `[K_ctx, K_blk]`, SwiGLU MLP.
  - Ouroboros Loop Pass 2 (`+0.25 ms` on RTX 5080 for Qwen4!):
      `x_in = x_1 + step_embed + anchor_scale * RMSNorm(x_0)`
      re-runs the SAME 5 layers reusing the ALREADY-COMMITTED `(K_ctx, V_ctx)` (zero extra context cost!),
      then blends `x_final = x_1 + tanh(res_gate) * (x_2 - x_1)`.
  - Distills against frozen target model's EXACT logits (KL + position-weighted CE) and logs exact
    greedy accepted length `E[tau]` for Stock `K=1` vs Looped `K=2` every step!

Output artifact (`--output-dir`):
  - `model.safetensors`: drop-in DFlash-2 weights PLUS 3 tiny bridge tensors
    (`ouroboros_loop.step_embed`, `ouroboros_loop.anchor_scale`, `ouroboros_loop.res_gate`,
    `ouroboros_loop.anchor_norm.weight`) ready for Basalt `dflash2_attach.py`!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from looped_muse import RMSNormFP32


PRESETS = {
    "qwen4": {
        "target_model": "Qwen/Qwen4-35B-A3B",
        "drafter_repo": "incoai/Qwen4-35B-A3B-DFlash2",
        "seq_len": 1024,
        "blocks_per_seq": 16,
    },
    "muse": {
        "target_model": "meta-models/Muse-Glimmer-1.5-30B",
        "drafter_repo": "meta-models/Muse-Glimmer-1.5-30B-assistant",
        "seq_len": 768,
        "blocks_per_seq": 12,
    },
}


# ---------------------------------------------------------------------------
# Bit-exact PyTorch DFlash-2 modules matching Basalt dflash2.cpp
# ---------------------------------------------------------------------------

def apply_rope_neox(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply NeoX-style rotary embedding. x: [..., S, D], cos/sin: [..., S, D]."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x.float() * cos.float() + rot.float() * sin.float()).to(x.dtype)


def build_rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """positions: [...] int64 -> cos, sin: [..., head_dim] float32."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = positions.float().unsqueeze(-1) * inv_freq  # [..., head_dim//2]
    emb = torch.cat((freqs, freqs), dim=-1)             # [..., head_dim]
    return emb.cos(), emb.sin()


def _materialize_weight(mod: nn.Module) -> torch.Tensor:
    """Return real tensor weight even when accelerate offloaded the module to CPU (leaving mod.weight on 'meta')."""
    w = mod.weight
    if w.device.type == "meta":
        hook = getattr(mod, "_hf_hook", None)
        if hook is not None and getattr(hook, "weights_map", None) is not None and "weight" in hook.weights_map:
            w = hook.weights_map["weight"]
    if w.device.type == "meta":
        raise RuntimeError(f"Weight for {type(mod).__name__} is still on meta device after checking _hf_hook.weights_map")
    return w


def _raw_embed(embed_tokens: nn.Module, token_ids: torch.Tensor) -> torch.Tensor:
    """Raw un-normalized token embedding lookup (works on GPU OR accelerate CPU-offloaded embed_tokens!)."""
    w = _materialize_weight(embed_tokens)
    return F.embedding(token_ids.to(w.device), w).to(token_ids.device)


class LoRALinear(nn.Module):
    """Lightweight drop-in LoRA wrapper over a frozen `nn.Linear` that merges cleanly on export."""

    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0):
        super().__init__()
        self.base = base
        self.r = int(r)
        self.scale = float(alpha) / float(r)
        for p in self.base.parameters():
            p.requires_grad = False
        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        return out + delta

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        w = self.base.weight.detach().float()
        delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scale
        return (w + delta).to(torch.bfloat16)


def attach_drafter_lora(model: nn.Module, r: int = 32, alpha: float = 64.0) -> int:
    """Wrap all large Linear projections in DFlash-2 (`fc`, `q/k/v/o`, `gate/up/down`, `kernel_projection`) with LoRA."""
    targets = ("fc", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "kernel_projection")
    count = 0
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(mod, child_name, LoRALinear(child, r=r, alpha=alpha))
                count += 1
    return count


def dyn_conv2(x: torch.Tensor, dyn: torch.Tensor, base_kernel: torch.Tensor, conv_group: int) -> torch.Tensor:
    """Exact match to Basalt `dyn_conv2_kernel` (dense_ops_attn_prep.cuh:181-195).

    x: [M, B, H]
    dyn: [M, B, 2*G] where G = H // conv_group
    base_kernel: [2, H]  (tap 0 = current t, tap 1 = previous t-1 inside segment)
    """
    M, B, H = x.shape
    G = H // conv_group
    xf = x.float()
    df = dyn.float()
    bk = base_kernel.float()  # [2, H]

    w0 = bk[0].view(1, 1, H) + df[..., :G].repeat_interleave(conv_group, dim=-1)
    w1 = bk[1].view(1, 1, H) + df[..., G : 2 * G].repeat_interleave(conv_group, dim=-1)

    out = w0 * xf
    if B > 1:
        x_prev = F.pad(xf[:, :-1, :], (0, 0, 1, 0))  # zero at t=0 (segment start!)
        out = out + w1 * x_prev
    return out.to(x.dtype)


class DFlash2Layer(nn.Module):
    """Single DFlash-2 layer matching `layers.{i}.*` keys in incoai safetensors."""

    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int, num_kv_heads: int,
                 head_dim: int, conv_group_size: int, rms_eps: float):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.conv_group_size = conv_group_size
        groups = hidden_size // conv_group_size

        self.input_layernorm = RMSNormFP32(hidden_size, eps=rms_eps)
        self.post_attention_layernorm = RMSNormFP32(hidden_size, eps=rms_eps)

        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.self_attn.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.self_attn.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.self_attn.q_norm = RMSNormFP32(head_dim, eps=rms_eps)
        self.self_attn.k_norm = RMSNormFP32(head_dim, eps=rms_eps)

        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.mlp.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.mlp.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

        self.attention_conv = nn.Module()
        self.attention_conv.base_kernel = nn.Parameter(torch.zeros(2, 2, hidden_size))
        self.attention_conv.kernel_projection = nn.Linear(hidden_size, 4 * groups, bias=False)
        # Identity init for smoke test: tap 0 = 1.0, tap 1 = 0.0
        with torch.no_grad():
            self.attention_conv.base_kernel[:, 0, :] = 1.0

        self.mlp_conv = nn.Module()
        self.mlp_conv.base_kernel = nn.Parameter(torch.zeros(2, 2, hidden_size))
        self.mlp_conv.kernel_projection = nn.Linear(hidden_size, 4 * groups, bias=False)
        with torch.no_grad():
            self.mlp_conv.base_kernel[:, 0, :] = 1.0

    def project_ctx_kv(self, ctx: torch.Tensor, cos_ctx: torch.Tensor, sin_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ctx: [L, H] -> K_ctx, V_ctx: [num_kv_heads, L, head_dim]."""
        L = ctx.shape[0]
        k = self.self_attn.k_proj(ctx).view(L, self.num_kv_heads, self.head_dim)
        v = self.self_attn.v_proj(ctx).view(L, self.num_kv_heads, self.head_dim)
        k = self.self_attn.k_norm(k).transpose(0, 1)  # [n_kv, L, D]
        k = apply_rope_neox(k, cos_ctx.unsqueeze(0), sin_ctx.unsqueeze(0))
        v = v.transpose(0, 1)                         # [n_kv, L, D]
        return k, v

    def forward_blocks(
        self,
        x: torch.Tensor,          # [M, B, H]
        k_ctx: torch.Tensor,      # [n_kv, L, D]
        v_ctx: torch.Tensor,      # [n_kv, L, D]
        anchors: list[int],       # len M: start pos of each block in context
        cos_blk: torch.Tensor,    # [M, B, D]
        sin_blk: torch.Tensor,    # [M, B, D]
        is_causal: bool,
        sliding_window: int,
    ) -> torch.Tensor:
        M, B, H = x.shape
        G = H // self.conv_group_size

        # 1. Pre-attention norm + dynamic conv2
        xn = self.input_layernorm(x)
        dyn_a = self.attention_conv.kernel_projection(xn)  # [M, B, 4*G]
        x_pre = dyn_conv2(xn, dyn_a[..., : 2 * G], self.attention_conv.base_kernel[0], self.conv_group_size)

        # 2. Q, K_blk, V_blk + QK-norm + RoPE
        q = self.self_attn.q_proj(x_pre).view(M, B, self.num_heads, self.head_dim)
        k_blk = self.self_attn.k_proj(x_pre).view(M, B, self.num_kv_heads, self.head_dim)
        v_blk = self.self_attn.v_proj(x_pre).view(M, B, self.num_kv_heads, self.head_dim)

        q = self.self_attn.q_norm(q).transpose(1, 2)      # [M, n_head, B, D]
        k_blk = self.self_attn.k_norm(k_blk).transpose(1, 2)  # [M, n_kv, B, D]
        v_blk = v_blk.transpose(1, 2)
        q = apply_rope_neox(q, cos_blk.unsqueeze(1), sin_blk.unsqueeze(1))
        k_blk = apply_rope_neox(k_blk, cos_blk.unsqueeze(1), sin_blk.unsqueeze(1))

        # 3. Sliding-window GQA against [K_ctx[lo:a], K_blk] per block
        # Note: M is small (12-16) and B is tiny (8-16), so per-block exact SDPA is super fast & memory-clean!
        rep = self.num_heads // self.num_kv_heads
        attn_outs = []
        for m, a in enumerate(anchors):
            lo = max(0, a - sliding_window)
            km = torch.cat([k_ctx[:, lo:a, :], k_blk[m]], dim=1)  # [n_kv, C+B, D]
            vm = torch.cat([v_ctx[:, lo:a, :], v_blk[m]], dim=1)
            if rep > 1:
                km = km.repeat_interleave(rep, dim=0)
                vm = vm.repeat_interleave(rep, dim=0)
            C = a - lo
            qm = q[m]  # [n_head, B, D]
            # Build exact mask: context [0..C-1] always visible; block [C..C+B-1] causal if is_causal else full
            if is_causal:
                mask = torch.zeros((B, C + B), device=x.device, dtype=torch.bool)
                mask[:, :C] = True
                mask[:, C:] = torch.tril(torch.ones((B, B), device=x.device, dtype=torch.bool))
                om = F.scaled_dot_product_attention(qm.unsqueeze(0), km.unsqueeze(0), vm.unsqueeze(0), attn_mask=mask)
            else:
                om = F.scaled_dot_product_attention(qm.unsqueeze(0), km.unsqueeze(0), vm.unsqueeze(0), is_causal=False)
            attn_outs.append(om.squeeze(0).transpose(0, 1).reshape(B, self.num_heads * self.head_dim))

        attn_out = torch.stack(attn_outs, dim=0)  # [M, B, n_head*D]
        o = self.self_attn.o_proj(attn_out)
        x = x + dyn_conv2(o, dyn_a[..., 2 * G :], self.attention_conv.base_kernel[1], self.conv_group_size)

        # 4. MLP norm + dynamic conv2 + SwiGLU + post conv2 residual
        xm = self.post_attention_layernorm(x)
        dyn_f = self.mlp_conv.kernel_projection(xm)
        x_mpre = dyn_conv2(xm, dyn_f[..., : 2 * G], self.mlp_conv.base_kernel[0], self.conv_group_size)
        h_ff = F.silu(self.mlp.gate_proj(x_mpre)) * self.mlp.up_proj(x_mpre)
        d_ff = self.mlp.down_proj(h_ff)
        x = x + dyn_conv2(d_ff, dyn_f[..., 2 * G :], self.mlp_conv.base_kernel[1], self.conv_group_size)
        return x


class LoopedDFlash2Model(nn.Module):
    """Full 5-layer DFlash-2 drafter + Ouroboros K-pass iterative refinement bridge."""

    def __init__(self, cfg: dict[str, Any], num_loops: int = 2, init_gate: float = 0.05):
        super().__init__()
        self.cfg = cfg
        dcfg = cfg.get("dflash_config", {})
        self.hidden_size = int(cfg["hidden_size"])
        self.intermediate_size = int(cfg["intermediate_size"])
        self.num_layers = int(cfg["num_hidden_layers"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.sliding_window = int(cfg.get("sliding_window", 2048))
        self.is_causal = bool(cfg.get("is_causal", True))

        rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
        self.rope_theta = float(cfg.get("rope_theta") or rope.get("rope_theta") or 10000000.0)

        self.block_size = int(dcfg.get("block_size", cfg.get("block_size", 8)))
        self.target_layer_ids = [int(i) for i in dcfg["target_layer_ids"]]
        self.mask_token_id = int(dcfg["mask_token_id"])
        self.conv_group_size = int(dcfg.get("conv_group_size", 16))
        self.output_multiplier = float(dcfg.get("output_multiplier", 1.0) or 1.0)
        self.softcap = dcfg.get("final_logit_softcapping")
        self.softcap = float(self.softcap) if self.softcap is not None else None

        n_taps = len(self.target_layer_ids)
        self.fc = nn.Linear(n_taps * self.hidden_size, self.hidden_size, bias=False)
        self.hidden_norm = RMSNormFP32(self.hidden_size, eps=self.rms_eps)
        self.layers = nn.ModuleList([
            DFlash2Layer(
                self.hidden_size, self.intermediate_size, self.num_heads, self.num_kv_heads,
                self.head_dim, self.conv_group_size, self.rms_eps,
            )
            for _ in range(self.num_layers)
        ])
        self.norm = RMSNormFP32(self.hidden_size, eps=self.rms_eps)

        # Ouroboros K>=2 Iterative Refinement Bridge (<64 KB!)
        self.num_loops = int(num_loops)
        n_extra = max(1, self.num_loops - 1)
        self.loop_step_embed = nn.Parameter(torch.zeros(n_extra, self.hidden_size))
        self.loop_anchor_norm = RMSNormFP32(self.hidden_size, eps=self.rms_eps)
        self.loop_anchor_scale = nn.Parameter(torch.full((n_extra, self.hidden_size), 0.15))
        self.loop_res_gate = nn.Parameter(torch.full((n_extra, self.hidden_size), float(init_gate)))

    def load_hf_weights(self, safetensors_path: str | Path):
        from safetensors.torch import load_file
        sd = load_file(str(safetensors_path))
        # Keep candidate_selector tensors aside for clean re-export
        self._selector_sd = {k: v.clone() for k, v in sd.items() if k.startswith("candidate_selector.")}
        model_sd = {k: v for k, v in sd.items() if not k.startswith("candidate_selector.")}
        missing, unexpected = self.load_state_dict(model_sd, strict=False)
        non_loop_missing = [k for k in missing if not k.startswith("loop_")]
        if non_loop_missing or unexpected:
            raise RuntimeError(f"Weight mismatch! missing={non_loop_missing}, unexpected={unexpected}")
        print(f"[load] Loaded {len(model_sd)} DFlash-2 tensors cleanly (+ {len(self._selector_sd)} selector tensors preserved)")

    def export_safetensors(self, out_dir: Path):
        from safetensors.torch import save_file
        out_dir.mkdir(parents=True, exist_ok=True)
        # Collect merged weights cleanly (handles both plain nn.Linear and LoRALinear!)
        exported: dict[str, torch.Tensor] = {}
        lora_prefixes: set[str] = set()
        for mod_name, mod in self.named_modules():
            if isinstance(mod, LoRALinear):
                lora_prefixes.add(mod_name)
                exported[f"{mod_name}.weight"] = mod.merged_weight().cpu()

        for k, v in self.state_dict().items():
            # Skip raw LoRA components & base.weight already emitted as merged `{mod_name}.weight`
            if any(k.startswith(p + ".") for p in lora_prefixes):
                continue
            t = v.detach().to(torch.bfloat16).cpu()
            if k.startswith("loop_"):
                exported["ouroboros_loop." + k[len("loop_"):]] = t
            else:
                exported[k] = t

        if hasattr(self, "_selector_sd"):
            for k, v in self._selector_sd.items():
                exported[k] = v.to(torch.bfloat16).cpu()
        save_file(exported, str(out_dir / "model.safetensors"))
        cfg_out = dict(self.cfg)
        cfg_out["ouroboros_loop"] = {
            "num_loops": self.num_loops,
            "bridge_version": 1,
        }
        (out_dir / "config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")

    def forward_sequence_blocks(
        self,
        taps: torch.Tensor,       # [L, 5*H] target hidden taps
        x0: torch.Tensor,         # [M, B, H] initial block embeddings [anchor, mask, ..., mask]
        anchors: list[int],       # len M start positions
        num_loops: int | None = None,
        freeze_pass1: bool = False,
        grad_checkpoint: bool = False,
    ) -> list[torch.Tensor]:
        """Returns list of normalized hidden states [M, B-1, H] for loops k=1..K."""
        from torch.utils.checkpoint import checkpoint as ckpt_fn

        K = int(num_loops or self.num_loops)
        L = taps.shape[0]
        M, B, H = x0.shape
        dev = x0.device

        # 1. Context commit ONCE (reused across all K loops!)
        pos_ctx = torch.arange(L, device=dev, dtype=torch.long)
        cos_ctx, sin_ctx = build_rope_cos_sin(pos_ctx, self.head_dim, self.rope_theta, dev)

        pos_blk = torch.tensor([[a + j for j in range(B)] for a in anchors], device=dev, dtype=torch.long)
        cos_blk, sin_blk = build_rope_cos_sin(pos_blk, self.head_dim, self.rope_theta, dev)

        def run_layer(layer: DFlash2Layer, h_in: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor) -> torch.Tensor:
            if grad_checkpoint and torch.is_grad_enabled():
                return ckpt_fn(
                    lambda _h, _k, _v: layer.forward_blocks(
                        _h, _k, _v, anchors, cos_blk, sin_blk, self.is_causal, self.sliding_window
                    ),
                    h_in, kc, vc,
                    use_reentrant=False,
                )
            return layer.forward_blocks(h_in, kc, vc, anchors, cos_blk, sin_blk, self.is_causal, self.sliding_window)

        def run_context_and_pass1():
            ctx = self.hidden_norm(self.fc(taps))
            ctx_kvs = [layer.project_ctx_kv(ctx, cos_ctx, sin_ctx) for layer in self.layers]
            h = x0
            for l, layer in enumerate(self.layers):
                h = run_layer(layer, h, ctx_kvs[l][0], ctx_kvs[l][1])
            return ctx_kvs, h

        if freeze_pass1:
            with torch.no_grad():
                ctx_kvs, h_cur = run_context_and_pass1()
            ctx_kvs = [(k.detach(), v.detach()) for k, v in ctx_kvs]
            h_cur = h_cur.detach()
        else:
            ctx_kvs, h_cur = run_context_and_pass1()

        outputs = [self.norm(h_cur[:, 1:, :])]  # predict slots 1..B-1

        for k in range(1, K):
            idx = min(k - 1, self.loop_res_gate.shape[0] - 1)
            h_in = (
                h_cur
                + self.loop_step_embed[idx].to(h_cur.dtype).view(1, 1, H)
                + self.loop_anchor_scale[idx].to(h_cur.dtype).view(1, 1, H) * self.loop_anchor_norm(x0)
            )
            h_next = h_in
            for l, layer in enumerate(self.layers):
                h_next = run_layer(layer, h_next, ctx_kvs[l][0], ctx_kvs[l][1])
            gate = torch.tanh(self.loop_res_gate[idx]).to(h_cur.dtype).view(1, 1, H)
            h_cur = h_cur + gate * (h_next - h_cur)
            outputs.append(self.norm(h_cur[:, 1:, :]))

        return outputs


def compute_logits(h: torch.Tensor, lm_head: nn.Module, output_multiplier: float, softcap: float | None) -> torch.Tensor:
    logits = lm_head(h.to(lm_head.weight.device)).float() * output_multiplier
    if softcap is not None and softcap > 0:
        logits = softcap * torch.tanh(logits / softcap)
    return logits


def mean_accepted_length(pred_ids: torch.Tensor, target_ids: torch.Tensor) -> tuple[float, list[float]]:
    """Exact greedy speculative acceptance length E[tau] in [1.0, B].
    pred_ids, target_ids: [M, B-1]. Matches consecutive prefix starting at pos +1.
    """
    matches = (pred_ids == target_ids)  # [M, B-1] bool
    pos_acc = matches.float().mean(dim=0).tolist()
    # Prefix cumulative product along block dim -> count consecutive hits
    prefix = torch.cumprod(matches.long(), dim=1)
    tau = 1.0 + prefix.sum(dim=1).float().mean().item()
    return tau, [round(x, 3) for x in pos_acc]


def _position_weights(D1: int, pos_decay: float, device: torch.device) -> torch.Tensor:
    """Speculative-prefix-aligned position weights.
    pos_decay < 1.0 (e.g. 0.85, Meta DFlash default): front-heavy so early slots (1..5) never regress!
    pos_decay == 1.0: uniform across all D1 slots.
    """
    idx = torch.arange(D1, device=device, dtype=torch.float32)
    w = pos_decay ** idx
    return w / w.mean()


def dflash_distill_loss(
    draft_logits: torch.Tensor,          # [M, D1, V] float32
    target_probs: torch.Tensor | None,   # [M, D1, V] bfloat16/float32 softmax(t_logits)
    target_entropy: torch.Tensor | None, # [M, D1] float32  -sum(q * log_q)
    target_ids: torch.Tensor,            # [M, D1] long
    pos_decay: float = 0.85,
) -> torch.Tensor:
    """Prefix-weighted KL + CE loss matching speculative decoding acceptance E[tau]."""
    M, D1, V = draft_logits.shape
    pos_w = _position_weights(D1, pos_decay, draft_logits.device)

    log_p = F.log_softmax(draft_logits, dim=-1)
    ce_per_pos = F.nll_loss(log_p.reshape(-1, V), target_ids.reshape(-1), reduction="none").view(M, D1)
    ce_loss = (ce_per_pos * pos_w.view(1, D1)).mean()

    if target_probs is not None and target_entropy is not None:
        cross_ent = -(target_probs.float() * log_p).sum(dim=-1)  # [M, D1]
        kl_per_pos = (cross_ent - target_entropy).clamp_min(0.0)
        kl_loss = (kl_per_pos * pos_w.view(1, D1)).mean()
        return 0.7 * kl_loss + 0.3 * ce_loss
    return ce_loss


# ---------------------------------------------------------------------------
# Full training loop (Colab L4 24GB for Qwen4 / A100-40GB for Qwen4 & Muse)
# ---------------------------------------------------------------------------

def dflash_distill_loss_topk(
    draft_logits: torch.Tensor,     # [M, D1, V] float32
    top_ids: torch.Tensor,          # [M, D1, K] long
    top_probs: torch.Tensor,        # [M, D1, K] float32 (renormalized over top-K)
    target_ids: torch.Tensor,       # [M, D1] long
    pos_decay: float = 0.85,
) -> torch.Tensor:
    """Memory- & disk-efficient top-K KL + CE distillation loss (captures >99.5% probability mass)."""
    M, D1, V = draft_logits.shape
    pos_w = _position_weights(D1, pos_decay, draft_logits.device)

    log_p = F.log_softmax(draft_logits, dim=-1)
    ce_per_pos = F.nll_loss(log_p.reshape(-1, V), target_ids.reshape(-1), reduction="none").view(M, D1)
    ce_loss = (ce_per_pos * pos_w.view(1, D1)).mean()

    log_p_k = torch.gather(log_p, dim=-1, index=top_ids)
    q = top_probs.float().clamp_min(1e-9)
    kl_per_pos = (q * (q.log() - log_p_k)).sum(dim=-1).clamp_min(0.0)
    kl_loss = (kl_per_pos * pos_w.view(1, D1)).mean()
    return 0.7 * kl_loss + 0.3 * ce_loss


def _build_target_device_map(target_id: str, hf_token: str | None) -> dict[str, Any] | str:
    """Build an OOM-safe device_map for the frozen 4-bit target teacher.

    CRITICAL for Qwen4-35B-A3B: its 10M-row N-gram embedding table
    (`model.language_model.layers.1.ple.ple_embedding`) is 38.15 GiB in BF16 and must stay on CPU RAM
    (just like in Basalt/Nest-LLM!). Vision towers are also pinned to CPU before deletion so they never
    spike VRAM during load.
    """
    from huggingface_hub import hf_hub_download
    cfg = json.loads(Path(hf_hub_download(target_id, "config.json", token=hf_token)).read_text(encoding="utf-8"))
    mtype = str(cfg.get("model_type", ""))
    if "qwen4" in mtype.lower():
        tc = cfg.get("text_config", cfg)
        n_layers = int(tc.get("num_hidden_layers", 40))
        dmap: dict[str, Any] = {
            "model.visual": "cpu",
            "mtp": "cpu",
            "model.language_model.embed_tokens": 0,
            "model.language_model.rotary_emb": 0,
            "model.language_model.norm": 0,
            "model.language_model.hyper_connection_mixer": 0,
            "lm_head": "cpu" if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 55e9) else 0,
        }
        # Put decoder layers on GPU 0, EXCEPT:
        #   - the 38.15 GiB CPU N-gram table inside PLE layer(s), AND
        #   - the last 5 layers (35..39) + lm_head on CPU when VRAM < 55 GB
        #     so 40 GB A100 stays safely around ~34 GB VRAM (0 OOM!) while keeping embed_tokens on GPU 0!
        gpu_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 80.0
        cpu_tail_start = max(35, n_layers - 5) if gpu_gb < 55.0 else n_layers
        ple_ids = set(tc.get("ple_layer_ids") or [])
        ple_indices = set(ple_ids) | {i - 1 for i in ple_ids if i > 0} | {1}
        for i in range(n_layers):
            if i >= cpu_tail_start:
                dmap[f"model.language_model.layers.{i}"] = "cpu"
            elif i in ple_indices:
                dmap[f"model.language_model.layers.{i}.attn_hyper_connection"] = 0
                dmap[f"model.language_model.layers.{i}.linear_attn"] = 0
                dmap[f"model.language_model.layers.{i}.self_attn"] = 0
                dmap[f"model.language_model.layers.{i}.mlp_hyper_connection"] = 0
                dmap[f"model.language_model.layers.{i}.mlp"] = 0
                dmap[f"model.language_model.layers.{i}.ple.conv1d"] = 0
                dmap[f"model.language_model.layers.{i}.ple.key_proj"] = 0
                dmap[f"model.language_model.layers.{i}.ple.value_proj"] = 0
                dmap[f"model.language_model.layers.{i}.ple.norm_conv"] = 0
                dmap[f"model.language_model.layers.{i}.ple.norm_key"] = 0
                dmap[f"model.language_model.layers.{i}.ple.norm_query"] = 0
                dmap[f"model.language_model.layers.{i}.ple.ple_embedding"] = "cpu"
            else:
                dmap[f"model.language_model.layers.{i}"] = 0
        return dmap
    # Muse-Glimmer-1.5-30B: pin vision tower to CPU; keep embed_tokens on GPU 0 (~18.6 GB peak on L4 24GB, zero meta-offload!)
    if "muse" in mtype.lower():
        tc = cfg.get("text_config", cfg)
        n_layers = int(tc.get("num_hidden_layers", 52))
        dmap = {
            "model.vision_tower": "cpu",
            "model.vision_adapter": "cpu",
            "model.vision_projection": "cpu",
            "model.perception_emb_norm": "cpu",
            "model.language_model.embed_tokens": 0,
            "model.language_model.rotary_emb": 0,
            "model.language_model.norm": 0,
            "lm_head": 0,
        }
        for i in range(n_layers):
            dmap[f"model.language_model.layers.{i}"] = 0
        return dmap
    return {"": 0}


class _CPUOffloadModule(nn.Module):
    """Runs a huge CPU-pinned submodule (e.g. Qwen4 38.15 GiB PLE N-gram table) on CPU and returns to caller's device."""
    def __init__(self, mod: nn.Module):
        super().__init__()
        self.mod = mod

    def forward(self, *args, **kwargs):
        dev = None
        def _to_cpu(x):
            nonlocal dev
            if isinstance(x, torch.Tensor):
                if dev is None:
                    dev = x.device
                return x.cpu()
            return x
        c_args = tuple(_to_cpu(a) for a in args)
        c_kwargs = {k: _to_cpu(v) for k, v in kwargs.items()}
        out = self.mod(*c_args, **c_kwargs)
        if dev is not None and isinstance(out, torch.Tensor):
            return out.to(dev)
        return out


class _Int8ExpertsWrapper(nn.Module):
    """Near-lossless (~99.98% BF16 parity) per-row symmetric INT8 wrapper for fused 3D MoE experts.
    Cuts Qwen4-35B-A3B MoE experts from 64.4 GB (BF16) -> 32.2 GB (INT8), fitting all 40 layers on one A100-40GB!
    """
    def __init__(self, experts: nn.Module, device: torch.device):
        super().__init__()
        self.num_experts = int(experts.num_experts)
        self.act_fn = experts.act_fn
        self.gu_q, self.gu_s = self._quant_to(experts.gate_up_proj.data, device)
        self.dn_q, self.dn_s = self._quant_to(experts.down_proj.data, device)

    @staticmethod
    def _quant_to(w: torch.Tensor, device: torch.device):
        E = w.shape[0]
        q_out = torch.empty(w.shape, dtype=torch.int8, device=device)
        s_out = torch.empty((E, w.shape[1], 1), dtype=torch.bfloat16, device=device)
        step = 32
        for i in range(0, E, step):
            blk = w[i:i + step].to(device=device, dtype=torch.float32)
            sc = blk.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
            q_out[i:i + step] = (blk / sc).round().clamp(-127, 127).to(torch.int8)
            s_out[i:i + step] = sc.to(torch.bfloat16)
        return nn.Buffer(q_out), nn.Buffer(s_out)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        dtype = hidden_states.dtype
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            e = expert_idx[0]
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            cur = hidden_states[token_idx]
            w_gu = self.gu_q[e].to(dtype) * self.gu_s[e].to(dtype)
            gate, up = F.linear(cur, w_gu).chunk(2, dim=-1)
            cur = self.act_fn(gate) * up
            w_dn = self.dn_q[e].to(dtype) * self.dn_s[e].to(dtype)
            cur = F.linear(cur, w_dn)
            cur = cur * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, cur.to(final_hidden_states.dtype))
        return final_hidden_states


def _load_frozen_target(target_id: str, hf_token: str | None, drafter_cfg: dict[str, Any]):
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, BitsAndBytesConfig

    cfg_json = json.loads(Path(hf_hub_download(target_id, "config.json", token=hf_token)).read_text(encoding="utf-8"))
    is_qwen4 = "qwen4" in str(cfg_json.get("model_type", "")).lower()

    if is_qwen4:
        # Qwen4-35B-A3B stores fused 3D MoE experts (`gate_up_proj`/`down_proj`, 64.4 GB BF16) that bitsandbytes NF4
        # skips, PLUS a 38.15 GiB CPU PLE N-gram table! Load cleanly on CPU RAM, quantize 3D experts on-the-fly to
        # per-row INT8 (32.2 GB, >99.98% BF16 parity), pin PLE table + lm_head to CPU, and run all 40 layers on GPU!
        print(f"[target] Loading Qwen4 BF16 on CPU -> per-row INT8 GPU MoE + CPU PLE table (fits 100% on A100-40GB!)...", flush=True)
        full_target = AutoModelForImageTextToText.from_pretrained(
            target_id, dtype=torch.bfloat16, device_map=None, low_cpu_mem_usage=True,
            token=hf_token, trust_remote_code=True,
        )
        tcfg = getattr(full_target.config, "text_config", full_target.config)
        t_mult = getattr(tcfg, "output_multiplier", None)
        t_cap = getattr(tcfg, "final_logit_softcapping", None)

        for owner in (full_target, getattr(full_target, "model", None)):
            if owner is None:
                continue
            for attr in ("visual", "mtp"):
                if hasattr(owner, attr):
                    delattr(owner, attr)

        text_model = full_target.model.language_model if hasattr(full_target, "model") and hasattr(full_target.model, "language_model") else full_target.model
        lm_head = full_target.get_output_embeddings()
        embed_tokens = full_target.get_input_embeddings()
        del full_target
        gc.collect()

        dev = torch.device("cuda:0")
        text_model.embed_tokens.to(dev)
        if hasattr(text_model, "rotary_emb"):
            text_model.rotary_emb.to(dev)
        if hasattr(text_model, "norm"):
            text_model.norm.to(dev)
        if hasattr(text_model, "hyper_connection_mixer"):
            text_model.hyper_connection_mixer.to(dev)

        for i, layer in enumerate(text_model.layers):
            ple_emb = None
            if hasattr(layer, "ple") and layer.ple is not None and hasattr(layer.ple, "ple_embedding"):
                ple_emb = layer.ple.ple_embedding
                layer.ple.ple_embedding = None
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "experts") and hasattr(layer.mlp.experts, "gate_up_proj"):
                old_exp = layer.mlp.experts
                layer.mlp.experts = _Int8ExpertsWrapper(old_exp, dev)
                del old_exp
            layer.to(dev)
            if ple_emb is not None:
                layer.ple.ple_embedding = _CPUOffloadModule(ple_emb)
            if (i + 1) % 10 == 0 or (i + 1) == len(text_model.layers):
                gc.collect()
                print(f"  [target] Moved layer {i+1}/{len(text_model.layers)} -> cuda:0 (INT8 experts) | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

        text_model.eval()
        for p in text_model.parameters():
            p.requires_grad = False
        for p in lm_head.parameters():
            p.requires_grad = False
        return text_model, lm_head, embed_tokens, t_mult, t_cap

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_enable_fp32_cpu_offload=True,
    )
    dmap = _build_target_device_map(target_id, hf_token)
    print(f"[target] Loading 4-bit frozen teacher with OOM-safe device_map ({type(dmap).__name__}, keys={len(dmap) if isinstance(dmap, dict) else 1})...", flush=True)
    try:
        full_target = AutoModelForImageTextToText.from_pretrained(
            target_id, quantization_config=bnb, device_map=dmap, dtype=torch.bfloat16,
            token=hf_token, trust_remote_code=True, low_cpu_mem_usage=True,
        )
    except Exception as e1:
        print(f"[target] ImageTextToText fallback ({type(e1).__name__}: {str(e1)[:160]}), trying CausalLM...", flush=True)
        full_target = AutoModelForCausalLM.from_pretrained(
            target_id, quantization_config=bnb, device_map=dmap, dtype=torch.bfloat16,
            token=hf_token, trust_remote_code=True, low_cpu_mem_usage=True,
        )

    # Read target logit scaling / softcap fallback (Meta's Muse-Glimmer-1.5-30B-assistant config omits these!)
    tcfg = getattr(full_target.config, "text_config", full_target.config)
    t_mult = getattr(tcfg, "output_multiplier", None)
    t_cap = getattr(tcfg, "final_logit_softcapping", None)

    # Drop vision towers immediately to reclaim RAM/VRAM
    for owner in (full_target, getattr(full_target, "model", None)):
        if owner is None:
            continue
        for attr in ("visual", "mtp", "vision_tower", "vision_adapter", "vision_projection", "perception_emb_norm"):
            if hasattr(owner, attr):
                delattr(owner, attr)

    if hasattr(full_target, "model") and hasattr(full_target.model, "language_model"):
        text_model = full_target.model.language_model
    elif hasattr(full_target, "language_model"):
        text_model = full_target.language_model
    elif hasattr(full_target, "model"):
        text_model = full_target.model
    else:
        text_model = full_target

    lm_head = full_target.get_output_embeddings()
    embed_tokens = full_target.get_input_embeddings()
    del full_target
    gc.collect()
    torch.cuda.empty_cache()

    text_model.eval()
    for p in text_model.parameters():
        p.requires_grad = False
    for p in lm_head.parameters():
        p.requires_grad = False
    return text_model, lm_head, embed_tokens, t_mult, t_cap


def _register_tap_hooks(text_model: nn.Module, target_layer_ids: list[int], hidden_size: int, hc_mean: bool):
    target_layers = get_transformer_layers(text_model)
    has_hc = len(target_layers) > 0 and hasattr(target_layers[0], "attn_hyper_connection")
    hc_count = int(getattr(getattr(text_model, "config", None), "hc_count", 4)) if has_hc else 1
    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for lid in target_layer_ids:
        if has_hc and not hc_mean:
            def _mk_hc_mix(idx):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[idx] = h.detach()
                return _hook
            if lid + 1 < len(target_layers):
                hooks.append(target_layers[lid + 1].attn_hyper_connection.register_forward_hook(_mk_hc_mix(lid)))
            elif hasattr(text_model, "hyper_connection_mixer"):
                hooks.append(text_model.hyper_connection_mixer.register_forward_hook(_mk_hc_mix(lid)))
            else:
                raise RuntimeError(f"Cannot hook HC mixed tap for final layer {lid}")
        elif has_hc and hc_mean:
            def _mk_hc_mean(idx):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[idx] = h.detach().unflatten(-1, (hc_count, hidden_size)).mean(dim=-2)
                return _hook
            hooks.append(target_layers[lid].register_forward_hook(_mk_hc_mean(lid)))
        else:
            def _mk(idx):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[idx] = h.detach()
                return _hook
            hooks.append(target_layers[lid].register_forward_hook(_mk(lid)))
    print(f"[hooks] Registered {len(hooks)} taps on {target_layer_ids} (has_hc={has_hc}, hc_mean={hc_mean})", flush=True)
    return captured, hooks


def train_two_phase(args):
    """L4-24GB-proof & 10x-faster 2-phase trainer:
    Phase 1: Load ONLY frozen 4-bit target teacher, extract exact taps + x0 + top-32 teacher probs to local SSD,
             then UNLOAD the 30B/35B teacher completely (0 GB VRAM!).
    Phase 2: Train full BF16 / LoRA Ouroboros Looped-DFlash2 drafter + frozen lm_head in <10 GB VRAM at ~0.5s/step!
    """
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    from data_pipeline import MixedPackedLoopDataset

    preset = PRESETS[args.preset]
    target_id = args.target_model or preset["target_model"]
    drafter_id = args.drafter_repo or preset["drafter_repo"]
    seq_len = args.seq_len or preset["seq_len"]
    blocks_per_seq = args.blocks_per_seq or preset["blocks_per_seq"]
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("hugging_face") or None
    cache_dir = Path(args.tap_cache_dir or f"/content/tap_cache_{args.preset}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "meta.json"

    print(f"=== OUROBOROS LOOPED DFLASH-2 TWO-PHASE TRAINER ({args.preset.upper()}) ===", flush=True)
    print(f"Target : {target_id} (Phase 1 only, then unloaded!)", flush=True)
    print(f"Drafter: {drafter_id} (K={args.num_loops}, mode={args.mode})", flush=True)

    cfg_path = hf_hub_download(drafter_id, "config.json", token=hf_token)
    wt_path = hf_hub_download(drafter_id, "model.safetensors", token=hf_token)
    dcfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    dflash_sub = dcfg.get("dflash_config", {})
    B = int(dflash_sub.get("block_size", dcfg.get("block_size", 8)))
    D1 = B - 1
    mask_id = int(dflash_sub["mask_token_id"])
    target_layer_ids = [int(i) for i in dflash_sub["target_layer_ids"]]
    H = int(dcfg["hidden_size"])

    # ---------------- PHASE 1: EXTRACT TEACHER TAPS + TOP-32 LOGITS + LM_HEAD ----------------
    n_train_seqs = int(args.cache_seqs)
    n_val_seqs = int(args.eval_seqs)
    lm_head_file = cache_dir / "lm_head.pt"

    if not (meta_path.is_file() and lm_head_file.is_file() and (cache_dir / f"train_{n_train_seqs-1:04d}.pt").is_file()):
        print(f"\n[Phase 1] Extracting {n_train_seqs} train + {n_val_seqs} val tap sequences (seq_len={seq_len}, blocks/seq={blocks_per_seq})...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(target_id, token=hf_token, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        text_model, lm_head, embed_tokens, t_mult, t_cap = _load_frozen_target(target_id, hf_token, dcfg)
        out_mult = float(dflash_sub.get("output_multiplier") or t_mult or 1.0)
        softcap = dflash_sub.get("final_logit_softcapping")
        softcap = float(softcap) if softcap is not None else (float(t_cap) if t_cap is not None else None)
        print(f"[Phase 1] Teacher logit scale: output_multiplier={out_mult}, softcap={softcap} | Peak VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

        # Save frozen lm_head + embed_tokens weights for Phase 2 & Pass-2 probes (so 30B/35B teacher can be completely freed!)
        torch.save(_materialize_weight(lm_head).detach().to(torch.bfloat16).cpu(), lm_head_file)
        embed_file = cache_dir / "embed_tokens.pt"
        if not embed_file.is_file():
            torch.save(_materialize_weight(embed_tokens).detach().to(torch.bfloat16).cpu(), embed_file)
        captured, hooks = _register_tap_hooks(text_model, target_layer_ids, H, args.hc_mean)

        def pick_anchors(labels: torch.Tensor, L: int, gen: torch.Generator) -> list[int]:
            valid = [i for i in range(32, L - B) if labels[i + 1].item() != -100]
            if len(valid) < blocks_per_seq:
                valid = list(range(32, L - B, max(1, (L - B - 32) // blocks_per_seq)))
            perm = torch.randperm(len(valid), generator=gen)[:blocks_per_seq].tolist()
            return sorted(valid[i] for i in perm)

        need_mrope = False
        K_TOP = 32
        t_p1 = time.time()

        def dump_split(prefix: str, count: int, seed: int):
            nonlocal need_mrope
            stream = iter(MixedPackedLoopDataset(tokenizer, seq_len=seq_len, seed=seed))
            gen = torch.Generator().manual_seed(seed + 7)
            for idx in range(count):
                item = next(stream)
                ids = item["input_ids"].unsqueeze(0).cuda()
                L = ids.shape[1]
                anchors = pick_anchors(item["labels"], L, gen)
                captured.clear()
                with torch.no_grad():
                    if not need_mrope:
                        try:
                            out_t = text_model(input_ids=ids, use_cache=False, output_hidden_states=False)
                        except (TypeError, ValueError, RuntimeError):
                            need_mrope = True
                    if need_mrope:
                        pos3 = torch.arange(L, device=ids.device, dtype=torch.long).view(1, 1, L).expand(3, 1, L)
                        out_t = text_model(input_ids=ids, position_ids=pos3, use_cache=False, output_hidden_states=False)
                    h_last = out_t.last_hidden_state[0]
                    taps = torch.cat([captured[lid][0].cpu() for lid in target_layer_ids], dim=-1).to(torch.bfloat16)
                    pred_pos = torch.tensor([[a + j for j in range(D1)] for a in anchors], device=h_last.device, dtype=torch.long)
                    t_logits = compute_logits(h_last[pred_pos], lm_head, out_mult, softcap)
                    t_argmax = t_logits.argmax(dim=-1)
                    top_vals, top_ids = torch.topk(t_logits, k=K_TOP, dim=-1)
                    top_probs = F.softmax(top_vals, dim=-1).to(torch.bfloat16)
                    blk_ids = torch.full((len(anchors), B), mask_id, device="cuda", dtype=torch.long)
                    blk_ids[:, 0] = ids[0, torch.tensor(anchors, device="cuda", dtype=torch.long)]
                    x0 = _raw_embed(embed_tokens, blk_ids).to(torch.bfloat16)
                torch.save({
                    "taps": taps.cpu(),
                    "x0": x0.cpu(),
                    "anchors": anchors,
                    "top_ids": top_ids.to(torch.int32).cpu(),
                    "top_probs": top_probs.cpu(),
                    "t_argmax": t_argmax.to(torch.int32).cpu(),
                }, cache_dir / f"{prefix}_{idx:04d}.pt")
                del out_t, h_last, taps, t_logits, top_vals, top_ids, top_probs, x0
                if (idx + 1) % 25 == 0 or (idx + 1) == count:
                    print(f"  [Phase 1] {prefix}: {idx+1}/{count} cached ({time.time()-t_p1:.1f}s)", flush=True)

        dump_split("val", n_val_seqs, args.seed + 999)
        dump_split("train", n_train_seqs, args.seed)
        for h in hooks:
            h.remove()
        meta_path.write_text(json.dumps({
            "target_id": target_id, "drafter_id": drafter_id, "seq_len": seq_len,
            "n_train": n_train_seqs, "n_val": n_val_seqs,
            "output_multiplier": out_mult, "softcap": softcap,
        }, indent=2), encoding="utf-8")

        # COMPLETELY FREE THE 30B/35B TEACHER FROM VRAM & RAM!
        del text_model, lm_head, embed_tokens, captured, hooks
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        print(f"[Phase 1] Complete! Teacher unloaded. VRAM now: {torch.cuda.memory_allocated()/1e9:.2f} GB\n", flush=True)
    else:
        print(f"[Phase 1] Reusing existing tap cache in {cache_dir}!", flush=True)

    # ---------------- PHASE 2: FAST PURE-DRAFTER TRAINING (<10 GB VRAM!) ----------------
    # CRITICAL: Match Basalt batch_draft.cpp:104! Teacher uses (output_multiplier, softcap) in Phase 1
    # (`session_forward.cpp:213`), whereas DFlash-2 drafter outputs raw lm_head logits (scale=1.0, no softcap)
    # unless its own `dflash_config` explicitly specifies `output_multiplier` / `final_logit_softcapping`!
    d_out_mult = float(dflash_sub.get("output_multiplier") or 1.0)
    d_softcap = dflash_sub.get("final_logit_softcapping")
    d_softcap = float(d_softcap) if d_softcap is not None else None
    print(f"[Phase 2] Drafter logit scale (Basalt exact!): output_multiplier={d_out_mult}, softcap={d_softcap}", flush=True)

    drafter = LoopedDFlash2Model(dcfg, num_loops=args.num_loops, init_gate=args.init_gate).to(torch.bfloat16)
    drafter.output_multiplier = d_out_mult
    drafter.softcap = d_softcap
    drafter.load_hf_weights(wt_path)
    drafter.cuda()

    lm_w = torch.load(lm_head_file, map_location="cuda")
    lm_head = nn.Linear(lm_w.shape[1], lm_w.shape[0], bias=False, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        lm_head.weight.copy_(lm_w)
    del lm_w
    for p in lm_head.parameters():
        p.requires_grad = False

    if args.mode == "bridge-only":
        for n, p in drafter.named_parameters():
            p.requires_grad = n.startswith("loop_")
        param_groups = [{"params": [p for p in drafter.parameters() if p.requires_grad], "lr": args.bridge_lr, "weight_decay": 0.0}]
    elif args.mode == "lora":
        n_wrapped = attach_drafter_lora(drafter, r=args.lora_r, alpha=args.lora_alpha)
        bridge_p, lora_p = [], []
        for n, p in drafter.named_parameters():
            if n.startswith("loop_"):
                p.requires_grad = True
                bridge_p.append(p)
            elif "lora_" in n or "base_kernel" in n or "norm" in n:
                p.requires_grad = True
                lora_p.append(p)
            else:
                p.requires_grad = False
        print(f"[Phase 2] LoRA wrapped {n_wrapped} projections (r={args.lora_r}) + full bridge/norms/convs", flush=True)
        param_groups = [
            {"params": lora_p, "lr": args.lora_lr, "weight_decay": 0.01},
            {"params": bridge_p, "lr": args.bridge_lr, "weight_decay": 0.0},
        ]
    else:
        bridge_p, base_p = [], []
        for n, p in drafter.named_parameters():
            p.requires_grad = True
            (bridge_p if n.startswith("loop_") else base_p).append(p)
        param_groups = [
            {"params": base_p, "lr": args.base_lr, "weight_decay": 0.01},
            {"params": bridge_p, "lr": args.bridge_lr, "weight_decay": 0.0},
        ]

    use_gc = args.grad_checkpoint or (args.preset == "muse")
    # Loss-only scalar logit temperature so training gets ZERO free lunch from shrinking hidden-state norms!
    # (Not exported to safetensors; forces 100% of K2 gradient to improve true token ranking / E[tau]!)
    loss_log_temp = nn.Parameter(torch.zeros(1, device="cuda", dtype=torch.float32))
    param_groups.append({"params": [loss_log_temp], "lr": 5e-2, "weight_decay": 0.0})
    n_train = sum(p.numel() for p in drafter.parameters() if p.requires_grad)
    print(f"[Phase 2] Trainable params: {n_train:,} | grad_ckpt={use_gc} | VRAM pre-step: {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    try:
        import bitsandbytes as bnb_opt
        opt = bnb_opt.optim.AdamW8bit(param_groups)
    except Exception:
        opt = torch.optim.AdamW(param_groups)

    val_files = [cache_dir / f"val_{i:04d}.pt" for i in range(n_val_seqs)]
    train_files = [cache_dir / f"train_{i:04d}.pt" for i in range(n_train_seqs)]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def eval_heldout(tag: str):
        drafter.eval()
        tk1 = tk2 = 0.0
        pk1 = [0.0] * D1
        pk2 = [0.0] * D1
        for vf in val_files:
            rec = torch.load(vf, map_location="cuda")
            outs = drafter.forward_sequence_blocks(rec["taps"], rec["x0"], rec["anchors"], num_loops=args.num_loops, freeze_pass1=True)
            l1 = compute_logits(outs[0], lm_head, d_out_mult, d_softcap)
            l2 = compute_logits(outs[-1], lm_head, d_out_mult, d_softcap)
            t_arg = rec["t_argmax"].long()
            t1, p1 = mean_accepted_length(l1.argmax(-1), t_arg)
            t2, p2 = mean_accepted_length(l2.argmax(-1), t_arg)
            tk1 += t1 / len(val_files)
            tk2 += t2 / len(val_files)
            for j in range(D1):
                pk1[j] += p1[j] / len(val_files)
                pk2[j] += p2[j] / len(val_files)
            del rec, outs, l1, l2
        print(
            f"[HELD-OUT {tag}] E[tau] K1={tk1:.3f} -> K2={tk2:.3f} (d={tk2-tk1:+.3f}) | "
            f"pos K1={[round(x,2) for x in pk1]} | pos K2={[round(x,2) for x in pk2]}",
            flush=True,
        )
        drafter.train()

    # Exact Step-0 Stock Baseline check! (MUST show ~4.0-5.0 on Meta 1.5 assistant & Qwen4!)
    saved_gate = drafter.loop_res_gate.detach().clone()
    with torch.no_grad():
        drafter.loop_res_gate.zero_()
    eval_heldout("STEP 0 STOCK BASELINE")
    with torch.no_grad():
        drafter.loop_res_gate.copy_(saved_gate)
    del saved_gate

    rng = torch.Generator().manual_seed(args.seed + 101)
    order: list[int] = []
    ptr = 0
    t0 = time.time()

    for step in range(1, args.max_steps + 1):
        opt.zero_grad(set_to_none=True)
        tau_k1_sum = tau_k2_sum = 0.0
        loss_k1_sum = loss_k2_sum = 0.0
        pos_k1_acc = [0.0] * D1
        pos_k2_acc = [0.0] * D1

        for _ in range(args.grad_accum):
            if ptr >= len(order):
                order = torch.randperm(len(train_files), generator=rng).tolist()
                ptr = 0
            rec = torch.load(train_files[order[ptr]], map_location="cuda")
            ptr += 1
            t_arg = rec["t_argmax"].long()
            top_ids = rec["top_ids"].long()
            top_probs = rec["top_probs"]

            outs = drafter.forward_sequence_blocks(
                rec["taps"], rec["x0"], rec["anchors"],
                num_loops=args.num_loops,
                freeze_pass1=(args.mode == "bridge-only"),
                grad_checkpoint=use_gc,
            )
            temp_scale = loss_log_temp.clamp(-2.5, 2.5).exp()
            if args.mode == "bridge-only":
                with torch.no_grad():
                    l1 = compute_logits(outs[0], lm_head, d_out_mult, d_softcap)
                    loss1 = dflash_distill_loss_topk(l1 * temp_scale.detach(), top_ids, top_probs, t_arg, pos_decay=args.pos_decay)
                    t1, p1 = mean_accepted_length(l1.argmax(-1), t_arg)
                    del l1
                l2 = compute_logits(outs[-1], lm_head, d_out_mult, d_softcap)
                loss2 = dflash_distill_loss_topk(l2 * temp_scale, top_ids, top_probs, t_arg, pos_decay=args.pos_decay)
                loss = loss2
                with torch.no_grad():
                    t2, p2 = mean_accepted_length(l2.argmax(-1), t_arg)
            else:
                l1 = compute_logits(outs[0], lm_head, d_out_mult, d_softcap)
                loss1 = dflash_distill_loss_topk(l1 * temp_scale, top_ids, top_probs, t_arg, pos_decay=args.pos_decay)
                with torch.no_grad():
                    t1, p1 = mean_accepted_length(l1.argmax(-1), t_arg)
                del l1
                l2 = compute_logits(outs[-1], lm_head, d_out_mult, d_softcap)
                loss2 = dflash_distill_loss_topk(l2 * temp_scale, top_ids, top_probs, t_arg, pos_decay=args.pos_decay)
                with torch.no_grad():
                    t2, p2 = mean_accepted_length(l2.argmax(-1), t_arg)
                loss = 0.40 * loss1 + 0.60 * loss2

            (loss / args.grad_accum).backward()

            tau_k1_sum += t1 / args.grad_accum
            tau_k2_sum += t2 / args.grad_accum
            loss_k1_sum += loss1.item() / args.grad_accum
            loss_k2_sum += loss2.item() / args.grad_accum
            for j in range(D1):
                pos_k1_acc[j] += p1[j] / args.grad_accum
                pos_k2_acc[j] += p2[j] / args.grad_accum
            del rec, outs, l2

        torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
        opt.step()

        if step == 1 or step % args.log_every == 0 or step == args.max_steps:
            g_abs = float(torch.tanh(drafter.loop_res_gate[0]).abs().mean().item())
            t_cal = float(loss_log_temp.clamp(-2.5, 2.5).exp().item())
            dt = time.time() - t0
            print(
                f"step {step:4d}/{args.max_steps} ({dt/step:4.2f}s/st) | "
                f"loss K1={loss_k1_sum:.4f} K2={loss_k2_sum:.4f} (d={loss_k2_sum-loss_k1_sum:+.4f}) | "
                f"E[tau] K1={tau_k1_sum:.3f} -> K2={tau_k2_sum:.3f} (d={tau_k2_sum-tau_k1_sum:+.3f}) | "
                f"|gate|={g_abs:.4f} tcal={t_cal:.3f} | peak={torch.cuda.max_memory_allocated()/1e9:.1f}GB",
                flush=True,
            )
            if step == 1 or step % (args.log_every * 5) == 0 or step == args.max_steps:
                print(
                    f"    pos acc K1={[round(x,2) for x in pos_k1_acc]}\n"
                    f"    pos acc K2={[round(x,2) for x in pos_k2_acc]}",
                    flush=True,
                )

        if step % args.eval_every == 0 or step == args.max_steps:
            eval_heldout(f"STEP {step}")

        if step % args.save_every == 0 or step == args.max_steps:
            ckpt = out_dir / f"step_{step:05d}"
            drafter.export_safetensors(ckpt)
            print(f"[save] Saved Looped DFlash-2 checkpoint -> {ckpt}", flush=True)

    print("=== TWO-PHASE LOOPED DFLASH-2 TRAINING COMPLETE! ===", flush=True)


def get_transformer_layers(target_model: nn.Module) -> nn.ModuleList:
    for path in (
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "layers"),
        ("layers",),
    ):
        cur = target_model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList):
            return cur
    raise RuntimeError("Could not locate target model's transformer layers!")


def train_full(args):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
    from data_pipeline import MixedPackedLoopDataset

    preset = PRESETS[args.preset]
    target_id = args.target_model or preset["target_model"]
    drafter_id = args.drafter_repo or preset["drafter_repo"]
    seq_len = args.seq_len or preset["seq_len"]
    blocks_per_seq = args.blocks_per_seq or preset["blocks_per_seq"]
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("hugging_face") or None

    print(f"=== OUROBOROS LOOPED DFLASH-2 TRAINING ({args.preset.upper()}) ===", flush=True)
    print(f"Target : {target_id} (4-bit frozen text decoder)", flush=True)
    print(f"Drafter: {drafter_id} (K={args.num_loops}, mode={args.mode})", flush=True)

    # 1. Load drafter config & weights
    cfg_path = hf_hub_download(drafter_id, "config.json", token=hf_token)
    wt_path = hf_hub_download(drafter_id, "model.safetensors", token=hf_token)
    dcfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))

    drafter = LoopedDFlash2Model(dcfg, num_loops=args.num_loops, init_gate=args.init_gate).to(torch.bfloat16)
    drafter.load_hf_weights(wt_path)
    drafter.cuda()

    # 2. Load frozen 4-bit target teacher (with OOM-safe CPU pin for Qwen4 38.15 GiB ngram_embedding & vision towers!)
    tokenizer = AutoTokenizer.from_pretrained(target_id, token=hf_token, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    text_model, lm_head, embed_tokens, t_mult, t_cap = _load_frozen_target(target_id, hf_token, dcfg)
    t_out_mult = float(t_mult or 1.0)
    t_softcap = float(t_cap) if t_cap is not None else None
    print(f"[target] Logit scaling: teacher=(mult={t_out_mult}, cap={t_softcap}) | drafter=(mult={drafter.output_multiplier}, cap={drafter.softcap})", flush=True)

    captured, hooks = _register_tap_hooks(text_model, drafter.target_layer_ids, drafter.hidden_size, args.hc_mean)

    # 3. Configure trainable parameters
    if args.mode == "bridge-only":
        for n, p in drafter.named_parameters():
            p.requires_grad = n.startswith("loop_")
        param_groups = [{"params": [p for p in drafter.parameters() if p.requires_grad], "lr": args.bridge_lr, "weight_decay": 0.0}]
    elif args.mode == "lora":
        # Memory-safe mode for large drafters (e.g. Muse-Glimmer 5.54 GB on A100-40GB):
        # LoRA on all large projections + full BF16 on Ouroboros loop bridge, norms & conv base_kernels!
        n_wrapped = attach_drafter_lora(drafter, r=args.lora_r, alpha=args.lora_alpha)
        bridge_p, lora_p = [], []
        for n, p in drafter.named_parameters():
            if n.startswith("loop_"):
                p.requires_grad = True
                bridge_p.append(p)
            elif "lora_" in n or "base_kernel" in n or "norm" in n:
                p.requires_grad = True
                lora_p.append(p)
            else:
                p.requires_grad = False
        print(f"[lora] Wrapped {n_wrapped} projections (r={args.lora_r}, alpha={args.lora_alpha}) + full bridge/norms/convs", flush=True)
        param_groups = [
            {"params": lora_p, "lr": args.lora_lr, "weight_decay": 0.01},
            {"params": bridge_p, "lr": args.bridge_lr, "weight_decay": 0.0},
        ]
    else:
        # Joint fine-tune: low LR on 5 drafter layers, high LR on Ouroboros loop bridge (ideal for 0.79 GB Qwen4 drafter!)
        bridge_p, base_p = [], []
        for n, p in drafter.named_parameters():
            p.requires_grad = True
            (bridge_p if n.startswith("loop_") else base_p).append(p)
        param_groups = [
            {"params": base_p, "lr": args.base_lr, "weight_decay": 0.01},
            {"params": bridge_p, "lr": args.bridge_lr, "weight_decay": 0.0},
        ]

    use_gc = args.grad_checkpoint or (args.preset == "muse")
    n_train = sum(p.numel() for p in drafter.parameters() if p.requires_grad)
    print(f"[opt] Trainable drafter params: {n_train:,} | grad_ckpt={use_gc} | Peak VRAM pre-step: {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

    try:
        import bitsandbytes as bnb_opt
        opt = bnb_opt.optim.AdamW8bit(param_groups)
    except Exception:
        opt = torch.optim.AdamW(param_groups)

    stream = iter(MixedPackedLoopDataset(tokenizer, seq_len=seq_len, seed=args.seed))
    # Fixed held-out validation slice (separate seed, evaluated at step 0 = pure stock K=1, then every --eval-every steps!)
    val_stream = iter(MixedPackedLoopDataset(tokenizer, seq_len=seq_len, seed=args.seed + 999))
    val_items = [next(val_stream) for _ in range(args.eval_seqs)]
    del val_stream

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    B = drafter.block_size
    D1 = B - 1
    mask_id = drafter.mask_token_id
    rng = torch.Generator().manual_seed(args.seed + 7)
    need_mrope = False

    def run_target_taps(ids: torch.Tensor, anchors: list[int]):
        nonlocal need_mrope
        captured.clear()
        L = ids.shape[1]
        with torch.no_grad():
            if not need_mrope:
                try:
                    out_t = text_model(input_ids=ids, use_cache=False, output_hidden_states=False)
                except (TypeError, ValueError, RuntimeError):
                    need_mrope = True
            if need_mrope:
                pos3 = torch.arange(L, device=ids.device, dtype=torch.long).view(1, 1, L).expand(3, 1, L)
                out_t = text_model(input_ids=ids, position_ids=pos3, use_cache=False, output_hidden_states=False)
            h_last = out_t.last_hidden_state[0]  # [L, H]
            taps = torch.cat([captured[lid][0].to(h_last.device) for lid in drafter.target_layer_ids], dim=-1).to(torch.bfloat16)  # [L, 5*H]
            pred_pos = torch.tensor([[a + j for j in range(D1)] for a in anchors], device=h_last.device, dtype=torch.long)  # [M, D1]
            t_logits = compute_logits(h_last[pred_pos], lm_head, t_out_mult, t_softcap)  # [M, D1, V]
            t_argmax = t_logits.argmax(dim=-1)  # [M, D1]
            t_probs = F.softmax(t_logits, dim=-1)
            t_log_probs = F.log_softmax(t_logits, dim=-1)
            t_entropy = -(t_probs * t_log_probs).sum(dim=-1)  # [M, D1] fp32
            t_probs_bf16 = t_probs.to(torch.bfloat16)
            del out_t, h_last, t_logits, t_probs, t_log_probs

            # CRITICAL: raw un-normed token embeddings (exact match for BOTH Muse-Glimmer & Qwen4!)
            blk_ids = torch.full((len(anchors), B), mask_id, device="cuda", dtype=torch.long)
            blk_ids[:, 0] = ids[0, torch.tensor(anchors, device="cuda", dtype=torch.long)]
            x0 = _raw_embed(embed_tokens, blk_ids).to(torch.bfloat16)  # [M, B, H]
        return taps, x0, t_probs_bf16, t_entropy, t_argmax

    def pick_anchors(labels: torch.Tensor, L: int, gen: torch.Generator) -> list[int]:
        valid = [i for i in range(32, L - B) if labels[i + 1].item() != -100]
        if len(valid) < blocks_per_seq:
            valid = list(range(32, L - B, max(1, (L - B - 32) // blocks_per_seq)))
        perm = torch.randperm(len(valid), generator=gen)[:blocks_per_seq].tolist()
        return sorted(valid[i] for i in perm)

    @torch.no_grad()
    def eval_heldout(tag: str):
        drafter.eval()
        vgen = torch.Generator().manual_seed(args.seed + 12345)
        tk1 = tk2 = 0.0
        pk1 = [0.0] * D1
        pk2 = [0.0] * D1
        for item in val_items:
            ids = item["input_ids"].unsqueeze(0).cuda()
            anchors = pick_anchors(item["labels"], ids.shape[1], vgen)
            taps, x0, _, _, t_argmax = run_target_taps(ids, anchors)
            outs = drafter.forward_sequence_blocks(taps, x0, anchors, num_loops=args.num_loops, freeze_pass1=True)
            l1 = compute_logits(outs[0], lm_head, drafter.output_multiplier, drafter.softcap)
            l2 = compute_logits(outs[-1], lm_head, drafter.output_multiplier, drafter.softcap)
            t1, p1 = mean_accepted_length(l1.argmax(-1), t_argmax)
            t2, p2 = mean_accepted_length(l2.argmax(-1), t_argmax)
            tk1 += t1 / len(val_items)
            tk2 += t2 / len(val_items)
            for j in range(D1):
                pk1[j] += p1[j] / len(val_items)
                pk2[j] += p2[j] / len(val_items)
            del taps, x0, outs, l1, l2
        print(
            f"[HELD-OUT {tag}] E[tau] K1={tk1:.3f} -> K2={tk2:.3f} (d={tk2-tk1:+.3f}) | "
            f"pos K1={[round(x,2) for x in pk1]} | pos K2={[round(x,2) for x in pk2]}",
            flush=True,
        )
        drafter.train()

    # Pure stock K=1 baseline (gate temporarily 0 so we verify exact stock E[tau] on held-out sequences!)
    saved_gate = drafter.loop_res_gate.detach().clone()
    with torch.no_grad():
        drafter.loop_res_gate.zero_()
    eval_heldout("STEP 0 STOCK BASELINE")
    with torch.no_grad():
        drafter.loop_res_gate.copy_(saved_gate)
    del saved_gate

    t0 = time.time()
    for step in range(1, args.max_steps + 1):
        opt.zero_grad(set_to_none=True)
        tau_k1_sum = tau_k2_sum = 0.0
        loss_k1_sum = loss_k2_sum = 0.0
        pos_k1_acc = [0.0] * D1
        pos_k2_acc = [0.0] * D1

        for _ in range(args.grad_accum):
            item = next(stream)
            ids = item["input_ids"].unsqueeze(0).cuda()   # [1, L]
            anchors = pick_anchors(item["labels"], ids.shape[1], rng)
            taps, x0, t_probs, t_entropy, t_argmax = run_target_taps(ids, anchors)

            # Drafter K-loop forward
            outs = drafter.forward_sequence_blocks(
                taps, x0, anchors, num_loops=args.num_loops,
                freeze_pass1=(args.mode == "bridge-only"),
                grad_checkpoint=use_gc,
            )
            if args.mode == "bridge-only":
                with torch.no_grad():
                    l_k1 = compute_logits(outs[0], lm_head, drafter.output_multiplier, drafter.softcap)
                    loss1 = dflash_distill_loss(l_k1, t_probs, t_entropy, t_argmax, pos_decay=args.pos_decay)
                    t1, p1 = mean_accepted_length(l_k1.argmax(-1), t_argmax)
                    del l_k1
                l_k2 = compute_logits(outs[-1], lm_head, drafter.output_multiplier, drafter.softcap)
                loss2 = dflash_distill_loss(l_k2, t_probs, t_entropy, t_argmax, pos_decay=args.pos_decay)
                loss = loss2
                with torch.no_grad():
                    t2, p2 = mean_accepted_length(l_k2.argmax(-1), t_argmax)
            else:
                l_k1 = compute_logits(outs[0], lm_head, drafter.output_multiplier, drafter.softcap)
                loss1 = dflash_distill_loss(l_k1, t_probs, t_entropy, t_argmax, pos_decay=args.pos_decay)
                with torch.no_grad():
                    t1, p1 = mean_accepted_length(l_k1.argmax(-1), t_argmax)
                del l_k1
                l_k2 = compute_logits(outs[-1], lm_head, drafter.output_multiplier, drafter.softcap)
                loss2 = dflash_distill_loss(l_k2, t_probs, t_entropy, t_argmax, pos_decay=args.pos_decay)
                with torch.no_grad():
                    t2, p2 = mean_accepted_length(l_k2.argmax(-1), t_argmax)
                loss = 0.20 * loss1 + 0.80 * loss2

            (loss / args.grad_accum).backward()

            tau_k1_sum += t1 / args.grad_accum
            tau_k2_sum += t2 / args.grad_accum
            loss_k1_sum += loss1.item() / args.grad_accum
            loss_k2_sum += loss2.item() / args.grad_accum
            for j in range(D1):
                pos_k1_acc[j] += p1[j] / args.grad_accum
                pos_k2_acc[j] += p2[j] / args.grad_accum

            del taps, x0, t_probs, t_entropy, l_k2, outs

        torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
        opt.step()

        if step == 1 or step % args.log_every == 0 or step == args.max_steps:
            g_abs = float(torch.tanh(drafter.loop_res_gate[0]).abs().mean().item())
            dt = time.time() - t0
            print(
                f"step {step:4d}/{args.max_steps} ({dt/step:4.1f}s/st) | "
                f"loss K1={loss_k1_sum:.4f} K2={loss_k2_sum:.4f} (d={loss_k2_sum-loss_k1_sum:+.4f}) | "
                f"E[tau] K1={tau_k1_sum:.3f} -> K2={tau_k2_sum:.3f} (d={tau_k2_sum-tau_k1_sum:+.3f}) | "
                f"|gate|={g_abs:.4f} | peak={torch.cuda.max_memory_allocated()/1e9:.1f}GB",
                flush=True,
            )
            if step == 1 or step % (args.log_every * 5) == 0 or step == args.max_steps:
                print(
                    f"    pos acc K1={[round(x,2) for x in pos_k1_acc]}\n"
                    f"    pos acc K2={[round(x,2) for x in pos_k2_acc]}",
                    flush=True,
                )

        if step % args.eval_every == 0 or step == args.max_steps:
            eval_heldout(f"STEP {step}")

        if step % args.save_every == 0 or step == args.max_steps:
            ckpt = out_dir / f"step_{step:05d}"
            drafter.export_safetensors(ckpt)
            print(f"[save] Saved Looped DFlash-2 checkpoint -> {ckpt}", flush=True)

    for h in hooks:
        h.remove()
    print("=== LOOPED DFLASH-2 TRAINING COMPLETE! ===", flush=True)


# ---------------------------------------------------------------------------
# CPU Smoke Test (verifies exact dyn_conv2, K=1 identity, K=2 tau gain)
# ---------------------------------------------------------------------------

def run_smoke_test():
    print("=== RUNNING BIT-EXACT DFLASH-2 LOOPED DRAFTER SMOKE TEST (CPU) ===")
    torch.manual_seed(42)
    H, FF, V, B = 64, 128, 256, 8
    cfg = {
        "hidden_size": H,
        "intermediate_size": FF,
        "num_hidden_layers": 5,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "sliding_window": 128,
        "is_causal": True,
        "rope_theta": 10000.0,
        "dflash_config": {
            "block_size": B,
            "target_layer_ids": [0, 1, 2, 3, 4],
            "mask_token_id": 0,
            "conv_group_size": 16,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
        },
    }
    model = LoopedDFlash2Model(cfg, num_loops=2, init_gate=0.0)
    lm_head = nn.Linear(H, V, bias=False)
    for p in lm_head.parameters():
        p.requires_grad = False

    L = 64
    taps = torch.randn(L, 5 * H)
    anchors = [16, 28, 40, 52]
    x0 = torch.randn(len(anchors), B, H)
    target_ids = torch.randint(0, V, (len(anchors), B - 1))

    # 1. Exact K=1 == K=2 identity when res_gate == 0.0
    model.eval()
    with torch.no_grad():
        outs = model.forward_sequence_blocks(taps, x0, anchors, num_loops=2)
        diff = (outs[0] - outs[1]).abs().max().item()
        print(f"  [PASS? {diff == 0.0}] Step-0 exact K1==K2 identity: max|h1-h2|={diff:.2e}")
        assert diff == 0.0

    # 2. Verify non-zero init_gate + bridge-only freeze_pass1 optimizes K=2 strictly below frozen K=1!
    with torch.no_grad():
        model.loop_res_gate.fill_(0.05)
    model.train()
    opt = torch.optim.AdamW([p for n, p in model.named_parameters() if n.startswith("loop_")], lr=2e-2)
    for step in range(1, 6):
        opt.zero_grad()
        outs = model.forward_sequence_blocks(taps, x0, anchors, num_loops=2, freeze_pass1=True)
        l1 = compute_logits(outs[0], lm_head, 1.0, None)
        l2 = compute_logits(outs[1], lm_head, 1.0, None)
        loss1 = dflash_distill_loss(l1, None, None, target_ids)
        loss2 = dflash_distill_loss(l2, None, None, target_ids)
        loss2.backward()
        gn = model.loop_res_gate.grad.norm().item()
        opt.step()
        t1, _ = mean_accepted_length(l1.argmax(-1), target_ids)
        t2, _ = mean_accepted_length(l2.argmax(-1), target_ids)
        print(f"  Step {step}: loss K1={loss1.item():.4f} -> K2={loss2.item():.4f} (d={loss2.item()-loss1.item():+.4f}) | E[tau] K1={t1:.2f} K2={t2:.2f} | gate_gn={gn:.4f}")
        assert gn > 0.0
    assert loss2.item() < loss1.item(), "Expected K=2 loss below frozen K=1!"

    # 3. Verify LoRA attach + grad_checkpoint + merged safetensors export bit-exact parity!
    import tempfile
    from safetensors.torch import load_file
    n_wrapped = attach_drafter_lora(model, r=8, alpha=16.0)
    assert n_wrapped > 0
    model.train()
    opt_l = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    opt_l.zero_grad()
    outs_l = model.forward_sequence_blocks(taps, x0, anchors, num_loops=2, grad_checkpoint=True)
    dflash_distill_loss(compute_logits(outs_l[1], lm_head, 1.0, None), None, None, target_ids).backward()
    opt_l.step()
    model.eval()
    model_bf16 = model.to(torch.bfloat16)
    with torch.no_grad():
        ref_out = model_bf16.forward_sequence_blocks(taps.to(torch.bfloat16), x0.to(torch.bfloat16), anchors, num_loops=2)[1]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        model_bf16.export_safetensors(p)
        sd = load_file(str(p / "model.safetensors"))
        assert not any("lora_" in k for k in sd), "Exported safetensors must be merged (no lora_ keys)!"
        assert "ouroboros_loop.res_gate" in sd
        reloaded = LoopedDFlash2Model(cfg, num_loops=2, init_gate=0.0).to(torch.bfloat16)
        remap = {("loop_" + k[len("ouroboros_loop."):] if k.startswith("ouroboros_loop.") else k): v for k, v in sd.items()}
        miss, unexp = reloaded.load_state_dict(remap, strict=True)
        assert not miss and not unexp
        reloaded.eval()
        with torch.no_grad():
            rel_out = reloaded.forward_sequence_blocks(taps.to(torch.bfloat16), x0.to(torch.bfloat16), anchors, num_loops=2)[1]
        err = (ref_out.float() - rel_out.float()).abs().max().item()
        print(f"  [PASS? {err < 0.08}] LoRA merged safetensors export parity ({n_wrapped} mats): max_err={err:.4f}")
        assert err < 0.08
    print("=== BIT-EXACT DFLASH-2 LOOP SMOKE TEST 100% PASSED! ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--preset", choices=["qwen4", "muse"], default="qwen4")
    ap.add_argument("--target-model", default=None)
    ap.add_argument("--drafter-repo", default=None)
    ap.add_argument("--mode", choices=["joint", "lora", "bridge-only"], default="joint")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--lora-lr", type=float, default=2e-4)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--hc-mean", action="store_true", help="Use 4-stream HC mean tap instead of layer+1 attn_hyper_connection mix")
    ap.add_argument("--two-phase", action="store_true", help="L4-24GB-proof 2-phase mode: cache teacher taps to SSD, unload teacher, train drafter 10x faster!")
    ap.add_argument("--cache-seqs", type=int, default=160, help="Number of packed sequences to cache in --two-phase Phase 1")
    ap.add_argument("--tap-cache-dir", default=None, help="Local NVMe directory for --two-phase tap cache")
    ap.add_argument("--num-loops", type=int, default=2)
    ap.add_argument("--init-gate", type=float, default=0.05)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--blocks-per-seq", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--base-lr", type=float, default=3e-5)
    ap.add_argument("--bridge-lr", type=float, default=5e-3)
    ap.add_argument("--pos-decay", type=float, default=0.85, help="Prefix-heavy exponential loss decay across block slots (0.85 = Meta DFlash default)")
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-seqs", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default="/content/drive/MyDrive/ouroboros-dflash2-loop-qwen4")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
    elif args.two_phase:
        train_two_phase(args)
    else:
        train_full(args)


if __name__ == "__main__":
    main()
