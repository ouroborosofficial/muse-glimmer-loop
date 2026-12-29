"""15-second Zero-Shot Pass-2 Strategy Probe on Cached Teacher Taps.

Tests whether TRUE Iterative Block-Diffusion Unmasking (feeding Pass-1's predicted token
embeddings `embed(t_hat_1)` — Layer 0's NATIVE input basis! — back into Pass 2) beats
stock K=1 on held-out sequences BEFORE we train a single step!

Uses the ALREADY-CACHED `/content/tap_cache_muse` (0s Phase 1!) and reads ONLY the single
`embed_tokens.weight` tensor directly from the cached HF shard via `safetensors.safe_open`.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from train_dflash2_loop import (
    PRESETS,
    LoopedDFlash2Model,
    compute_logits,
    mean_accepted_length,
)


def load_embed_weight_fast(target_id: str, hf_token: str | None) -> torch.Tensor:
    """Load ONLY `embed_tokens.weight` directly from the cached HF safetensors shard (~1s!)."""
    idx_path = hf_hub_download(target_id, "model.safetensors.index.json", token=hf_token)
    wm = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]
    key = None
    for cand in ("model.language_model.embed_tokens.weight", "language_model.model.embed_tokens.weight", "model.embed_tokens.weight"):
        if cand in wm:
            key = cand
            break
    if key is None:
        raise RuntimeError("Could not find embed_tokens.weight in index!")
    shard_path = hf_hub_download(target_id, wm[key], token=hf_token)
    with safe_open(shard_path, framework="pt", device="cuda") as f:
        w = f.get_tensor(key).to(torch.bfloat16)
    print(f"[embed] Loaded {key} {tuple(w.shape)} from {wm[key]} in GPU BF16", flush=True)
    return w


@torch.no_grad()
def run_one_pass(drafter: LoopedDFlash2Model, taps: torch.Tensor, x_in: torch.Tensor, anchors: list[int], ctx_kvs=None):
    """Run a single 5-layer DFlash-2 forward pass, optionally reusing precomputed (K_ctx, V_ctx)."""
    from train_dflash2_loop import build_rope_cos_sin

    L = taps.shape[0]
    M, B, H = x_in.shape
    dev = x_in.device
    if ctx_kvs is None:
        pos_ctx = torch.arange(L, device=dev, dtype=torch.long)
        cos_ctx, sin_ctx = build_rope_cos_sin(pos_ctx, drafter.head_dim, drafter.rope_theta, dev)
        ctx = drafter.hidden_norm(drafter.fc(taps))
        ctx_kvs = [layer.project_ctx_kv(ctx, cos_ctx, sin_ctx) for layer in drafter.layers]

    pos_blk = torch.tensor([[a + j for j in range(B)] for a in anchors], device=dev, dtype=torch.long)
    cos_blk, sin_blk = build_rope_cos_sin(pos_blk, drafter.head_dim, drafter.rope_theta, dev)

    h = x_in
    for l, layer in enumerate(drafter.layers):
        h = layer.forward_blocks(h, ctx_kvs[l][0], ctx_kvs[l][1], anchors, cos_blk, sin_blk, drafter.is_causal, drafter.sliding_window)
    return drafter.norm(h[:, 1:, :]), h, ctx_kvs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["muse", "qwen4"], default="muse")
    ap.add_argument("--tap-cache-dir", default=None)
    ap.add_argument("--max-val", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    preset = PRESETS[args.preset]
    target_id = preset["target_model"]
    drafter_id = preset["drafter_repo"]
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("hugging_face") or None
    cache_dir = Path(args.tap_cache_dir or f"/content/tap_cache_{args.preset}")

    cmeta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    t_out_mult = float(cmeta["output_multiplier"])
    t_softcap = cmeta["softcap"]

    cfg_path = hf_hub_download(drafter_id, "config.json", token=hf_token)
    wt_path = hf_hub_download(drafter_id, "model.safetensors", token=hf_token)
    dcfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    # CRITICAL: Match Basalt batch_draft.cpp:104! Drafter uses raw lm_head (scale=1.0, no softcap) unless dflash_config specifies otherwise!
    dsub = dcfg.get("dflash_config", {})
    out_mult = float(dsub.get("output_multiplier") or 1.0)
    softcap = float(dsub["final_logit_softcapping"]) if dsub.get("final_logit_softcapping") is not None else None
    print(f"[scale] Teacher: mult={t_out_mult:.4f} cap={t_softcap} | Drafter (Basalt exact!): mult={out_mult:.4f} cap={softcap}", flush=True)

    drafter = LoopedDFlash2Model(dcfg, num_loops=2, init_gate=0.0).to(torch.bfloat16)
    drafter.load_hf_weights(wt_path)
    drafter.cuda().eval()

    lm_w = torch.load(cache_dir / "lm_head.pt", map_location="cuda")
    lm_head = nn.Linear(lm_w.shape[1], lm_w.shape[0], bias=False, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        lm_head.weight.copy_(lm_w)
    del lm_w

    emb_cache = cache_dir / "embed_tokens.pt"
    if emb_cache.is_file():
        emb_w = torch.load(emb_cache, map_location="cuda").to(torch.bfloat16)
        print(f"[embed] Loaded cached {emb_cache} {tuple(emb_w.shape)}", flush=True)
    else:
        emb_w = load_embed_weight_fast(target_id, hf_token)
        torch.save(emb_w.cpu(), emb_cache)
        print(f"[embed] Saved {emb_cache} for fast Phase-2 training reuse!", flush=True)

    val_files = sorted(cache_dir.glob("val_*.pt"))[: args.max_val]
    B = drafter.block_size
    D1 = B - 1
    mask_emb = emb_w[drafter.mask_token_id]  # [H]

    print(f"\n=== ZERO-SHOT PASS-2 STRATEGY PROBE ({len(val_files)} held-out seqs, B={B}) ===", flush=True)

    # Pre-run Pass 1 once on all val files and verify exact CE/KL loss at scale=1.0 vs wrong 0.196!
    pass1_cache = []
    ce_raw_sum = ce_shrunk_sum = conf_raw_sum = conf_shrunk_sum = 0.0
    for vf in val_files:
        rec = torch.load(vf, map_location="cuda")
        h1_norm, h1_raw, ctx_kvs = run_one_pass(drafter, rec["taps"], rec["x0"], rec["anchors"])
        l1 = compute_logits(h1_norm, lm_head, out_mult, softcap)
        l1_shrunk = compute_logits(h1_norm, lm_head, t_out_mult, t_softcap)
        t_arg = rec["t_argmax"].long()
        ce_raw_sum += F.cross_entropy(l1.reshape(-1, l1.shape[-1]), t_arg.reshape(-1)).item() / len(val_files)
        ce_shrunk_sum += F.cross_entropy(l1_shrunk.reshape(-1, l1.shape[-1]), t_arg.reshape(-1)).item() / len(val_files)
        p1 = F.softmax(l1, dim=-1)
        conf1, pred1 = p1.max(dim=-1)  # [M, D1]
        conf_raw_sum += conf1[:, 0].mean().item() / len(val_files)
        conf_shrunk_sum += F.softmax(l1_shrunk, dim=-1).max(dim=-1)[0][:, 0].mean().item() / len(val_files)
        pass1_cache.append((rec, h1_raw, ctx_kvs, pred1, conf1))
    print(f"[DIAGNOSTIC] Stock K=1 @ scale=1.0 (Basalt exact): CE={ce_raw_sum:.3f}, pos1 mean_conf={conf_raw_sum:.3f}", flush=True)
    print(f"[DIAGNOSTIC] Stock K=1 @ scale={t_out_mult:.3f} (WRONG!) : CE={ce_shrunk_sum:.3f}, pos1 mean_conf={conf_shrunk_sum:.3f}\n", flush=True)

    def report(name: str, preds_list: list[torch.Tensor]):
        tot_tau = 0.0
        pos_acc = [0.0] * D1
        for (rec, *_), pred in zip(pass1_cache, preds_list):
            t, p = mean_accepted_length(pred, rec["t_argmax"].long())
            tot_tau += t / len(pass1_cache)
            for j in range(D1):
                pos_acc[j] += p[j] / len(pass1_cache)
        print(f"  {name:38s} | E[tau]={tot_tau:.3f} | pos={[round(x, 2) for x in pos_acc[:10]]}", flush=True)
        return tot_tau

    # 1. Stock K=1 baseline
    base_tau = report("Stock K=1 (baseline)", [x[3] for x in pass1_cache])

    # 2. Oracle upper bound: what if slots 1..m had PERFECT ground-truth embeddings in Pass 2?
    for m in (1, 2, 3, 4):
        preds = []
        for rec, h1_raw, ctx_kvs, pred1, conf1 in pass1_cache:
            x2 = rec["x0"].clone()
            gt_ids = rec["t_argmax"].long()[:, :m]  # [M, m]
            x2[:, 1 : 1 + m, :] = F.embedding(gt_ids, emb_w)
            h2_norm, _, _ = run_one_pass(drafter, rec["taps"], x2, rec["anchors"], ctx_kvs=ctx_kvs)
            pred2 = compute_logits(h2_norm, lm_head, out_mult, softcap).argmax(-1)
            # Keep Pass-1 (or GT) for 0..m-1, use Pass-2 for m..D1-1
            comb = pred1.clone()
            comb[:, m:] = pred2[:, m:]
            preds.append(comb)
        report(f"Oracle-embed prefix m={m} (upper bnd)", preds)

    # 3. Zero-Shot Fixed Prefix Unmasking: unmask slots 1..m with Pass-1's OWN argmax!
    for m in sorted(set(x for x in (1, 2, 3, 4, 5, 6, 8, D1) if x <= D1)):
        preds_keep = []
        preds_full = []
        for rec, h1_raw, ctx_kvs, pred1, conf1 in pass1_cache:
            x2 = rec["x0"].clone()
            x2[:, 1 : 1 + m, :] = F.embedding(pred1[:, :m], emb_w)
            h2_norm, _, _ = run_one_pass(drafter, rec["taps"], x2, rec["anchors"], ctx_kvs=ctx_kvs)
            pred2 = compute_logits(h2_norm, lm_head, out_mult, softcap).argmax(-1)
            comb = pred1.clone()
            if m < D1:
                comb[:, m:] = pred2[:, m:]
            preds_keep.append(comb)
            preds_full.append(pred2)
        report(f"ZeroShot Unmask m={m:2d} (keep 1..m)", preds_keep)
        if m in (2, 3, 4, D1):
            report(f"ZeroShot Unmask m={m:2d} (overwrite all)", preds_full)

    # 4. Zero-Shot Confidence-Gated Prefix Unmasking: unmask consecutive prefix while conf > thresh!
    for thr in (0.4, 0.55, 0.7, 0.85):
        preds = []
        for rec, h1_raw, ctx_kvs, pred1, conf1 in pass1_cache:
            x2 = rec["x0"].clone()
            # Consecutive confident prefix per block!
            ok = (conf1 >= thr).long()
            pref_mask = torch.cumprod(ok, dim=1).bool()  # [M, D1]
            p_emb = F.embedding(pred1, emb_w)            # [M, D1, H]
            x2[:, 1:, :] = torch.where(pref_mask.unsqueeze(-1), p_emb, x2[:, 1:, :])
            h2_norm, _, _ = run_one_pass(drafter, rec["taps"], x2, rec["anchors"], ctx_kvs=ctx_kvs)
            pred2 = compute_logits(h2_norm, lm_head, out_mult, softcap).argmax(-1)
            comb = torch.where(pref_mask, pred1, pred2)
            preds.append(comb)
        report(f"ZeroShot Conf-Prefix thr={thr:.2f}", preds)

    # 5. Zero-Shot Soft Interpolation: x2 = conf * embed(pred1) + (1 - conf) * embed(MASK)
    for alpha in (0.5, 1.0):
        preds = []
        for rec, h1_raw, ctx_kvs, pred1, conf1 in pass1_cache:
            x2 = rec["x0"].clone()
            p_emb = F.embedding(pred1, emb_w)
            w = (alpha * conf1).clamp(0.0, 1.0).to(torch.bfloat16).unsqueeze(-1)
            x2[:, 1:, :] = w * p_emb + (1.0 - w) * mask_emb.view(1, 1, -1)
            h2_norm, _, _ = run_one_pass(drafter, rec["taps"], x2, rec["anchors"], ctx_kvs=ctx_kvs)
            pred2 = compute_logits(h2_norm, lm_head, out_mult, softcap).argmax(-1)
            preds.append(pred2)
        report(f"ZeroShot Soft-Mix alpha={alpha:.1f}", preds)

    print(f"\nDone in {time.time() - t0:.1f}s! Stock baseline E[tau]={base_tau:.3f}", flush=True)


if __name__ == "__main__":
    main()
