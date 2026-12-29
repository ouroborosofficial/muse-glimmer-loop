"""Ouroboros Multi-Step Masked Block-Diffusion DFlash-2 Trainer (Zero Extra Parameters!).

Breaks the 1-step conditional-independence ceiling of stock DFlash-2:
  - Pass 1 (m=0): [e(anchor), e(MASK), ..., e(MASK)] -> predicts slots 1..B-1.
  - Pass 2 (m>=1): Unmasks Pass-1's prefix [e(anchor), e(pred_1..m), e(MASK)...] and re-runs
    the EXACT SAME 5 DFlash-2 layers reusing the ALREADY-COMPUTED context KVs (0 extra fc/KV cost!).
  - Exact Zero-Exposure-Bias Theorem: because speculative E[tau] is a consecutive prefix match,
    slots m+1..B-1 ONLY ever matter when pred_1..m == gt_1..m identically! Training Pass 2 on
    exact GT prefix embeddings e(gt_1..m) therefore has ZERO train/test mismatch on the acceptance path!

Reuses the existing Phase-1 tap cache (taps + x0 + top_ids + top_probs + t_argmax + lm_head.pt + embed_tokens.pt).
Exports a 100% drop-in compatible DFlash-2 `model.safetensors` (exact same 78 + 3 tensors, ZERO new weights!).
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
from safetensors.torch import save_file

from train_dflash2_loop import (
    PRESETS,
    LoopedDFlash2Model,
    build_rope_cos_sin,
    compute_logits,
    dflash_distill_loss_topk,
    mean_accepted_length,
)


def forward_one_pass(
    drafter: LoopedDFlash2Model,
    taps: torch.Tensor,
    x_in: torch.Tensor,
    anchors: list[int],
    ctx_kvs=None,
):
    """Run one 5-layer DFlash-2 pass, optionally reusing precomputed (K_ctx, V_ctx)."""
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
        h = layer.forward_blocks(
            h, ctx_kvs[l][0], ctx_kvs[l][1], anchors, cos_blk, sin_blk, drafter.is_causal, drafter.sliding_window
        )
    return drafter.norm(h[:, 1:, :]), ctx_kvs


def export_dropin_safetensors(drafter: LoopedDFlash2Model, out_dir: Path, meta: dict):
    """Export exact drop-in stock-schema DFlash-2 safetensors (NO extra loop_* tensors!)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, torch.Tensor] = {}
    for k, v in drafter.state_dict().items():
        if k.startswith("loop_"):
            continue
        exported[k] = v.detach().to(torch.bfloat16).cpu()
    if hasattr(drafter, "_selector_sd"):
        for k, v in drafter._selector_sd.items():
            exported[k] = v.to(torch.bfloat16).cpu()
    save_file(exported, str(out_dir / "model.safetensors"))
    cfg_out = dict(drafter.cfg)
    cfg_out["ouroboros_diffusion"] = meta
    (out_dir / "config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")


@torch.no_grad()
def eval_all_strategies(
    drafter: LoopedDFlash2Model,
    lm_head: nn.Module,
    emb_w: torch.Tensor,
    val_files: list[Path],
    d_out_mult: float,
    d_softcap: float | None,
    tag: str,
) -> dict[str, float]:
    drafter.eval()
    D1 = drafter.block_size - 1
    n_val = len(val_files)

    totals: dict[str, float] = {}
    pos_sums: dict[str, list[float]] = {}

    def acc(name: str, pred: torch.Tensor, t_arg: torch.Tensor):
        t, p = mean_accepted_length(pred, t_arg)
        totals[name] = totals.get(name, 0.0) + t / n_val
        if name not in pos_sums:
            pos_sums[name] = [0.0] * D1
        for j in range(D1):
            pos_sums[name][j] += p[j] / n_val

    for vf in val_files:
        rec = torch.load(vf, map_location="cuda")
        t_arg = rec["t_argmax"].long()
        x0 = rec["x0"]
        taps = rec["taps"]
        anchors = rec["anchors"]

        # Pass 1 (K=1)
        h1, ctx_kvs = forward_one_pass(drafter, taps, x0, anchors, ctx_kvs=None)
        l1 = compute_logits(h1, lm_head, d_out_mult, d_softcap)
        p1_prob = F.softmax(l1, dim=-1)
        conf1, pred1 = p1_prob.max(dim=-1)
        acc("K1_stock", pred1, t_arg)

        # K=2 Fixed prefix unmasking (m = 1, 2, 3)
        preds_m = {}
        for m in (1, 2, 3):
            if m >= D1:
                continue
            x2 = x0.clone()
            x2[:, 1 : 1 + m, :] = F.embedding(pred1[:, :m], emb_w)
            h2, _ = forward_one_pass(drafter, taps, x2, anchors, ctx_kvs=ctx_kvs)
            pred2 = compute_logits(h2, lm_head, d_out_mult, d_softcap).argmax(-1)
            comb = pred1.clone()
            comb[:, m:] = pred2[:, m:]
            preds_m[m] = comb
            acc(f"K2_unmask_m{m}", comb, t_arg)

        # K=2 Confidence-gated prefix unmasking (unmask longest consecutive prefix with conf >= thr, min 1, max D1-1)
        for thr in (0.45, 0.60, 0.75):
            ok = (conf1 >= thr).long()
            pref = torch.cumprod(ok, dim=1).bool()  # [M, D1]
            # Never unmask final slot D1-1 (nothing left after it)
            pref[:, -1] = False
            x2 = x0.clone()
            p_emb = F.embedding(pred1, emb_w)
            x2[:, 1:, :] = torch.where(pref.unsqueeze(-1), p_emb, x2[:, 1:, :])
            h2, _ = forward_one_pass(drafter, taps, x2, anchors, ctx_kvs=ctx_kvs)
            pred2 = compute_logits(h2, lm_head, d_out_mult, d_softcap).argmax(-1)
            comb = torch.where(pref, pred1, pred2)
            acc(f"K2_conf_{thr:.2f}", comb, t_arg)

        # K=3 Two-stage unmasking: m=1 -> m=3, and m=2 -> m=4
        for m1, m2 in ((1, 3), (2, 4)):
            if m2 >= D1 or m1 not in preds_m:
                continue
            c1 = preds_m[m1]
            x3 = x0.clone()
            x3[:, 1 : 1 + m2, :] = F.embedding(c1[:, :m2], emb_w)
            h3, _ = forward_one_pass(drafter, taps, x3, anchors, ctx_kvs=ctx_kvs)
            pred3 = compute_logits(h3, lm_head, d_out_mult, d_softcap).argmax(-1)
            comb3 = c1.clone()
            comb3[:, m2:] = pred3[:, m2:]
            acc(f"K3_m{m1}_m{m2}", comb3, t_arg)

        del rec, h1, ctx_kvs, l1, p1_prob

    base = totals["K1_stock"]
    print(f"\n=== [HELD-OUT {tag}] (n_val={n_val} seqs, {n_val*16} blocks) ===", flush=True)
    for k, v in totals.items():
        pos_str = [round(x, 2) for x in pos_sums[k]]
        print(f"  {k:16s} | E[tau]={v:.3f} (d={v-base:+.3f}) | pos={pos_str}", flush=True)
    drafter.train()
    return totals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["muse", "qwen4"], default="qwen4")
    ap.add_argument("--tap-cache-dir", default="/dev/shm/tap_cache_qwen4")
    ap.add_argument("--output-dir", default="/root/qwen4-diffusion-out")
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--pos-decay", type=float, default=0.85)
    ap.add_argument("--k1-weight", type=float, default=0.35)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    preset = PRESETS[args.preset]
    drafter_id = preset["drafter_repo"]
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("hugging_face") or None
    cache_dir = Path(args.tap_cache_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_path = hf_hub_download(drafter_id, "config.json", token=hf_token)
    wt_path = hf_hub_download(drafter_id, "model.safetensors", token=hf_token)
    dcfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    dsub = dcfg.get("dflash_config", {})
    d_out_mult = float(dsub.get("output_multiplier") or 1.0)
    d_softcap = float(dsub["final_logit_softcapping"]) if dsub.get("final_logit_softcapping") is not None else None

    print(f"=== OUROBOROS MULTI-STEP MASKED BLOCK-DIFFUSION DFLASH-2 ({args.preset.upper()}) ===", flush=True)
    print(f"Drafter: {drafter_id} | lr={args.lr} | steps={args.max_steps} | k1_w={args.k1_weight}", flush=True)

    drafter = LoopedDFlash2Model(dcfg, num_loops=1, init_gate=0.0).to(torch.bfloat16)
    drafter.load_hf_weights(wt_path)
    # Freeze unused loop_* params so optimizer doesn't touch them
    for n, p in drafter.named_parameters():
        p.requires_grad = not n.startswith("loop_")
    drafter.cuda()

    lm_w = torch.load(cache_dir / "lm_head.pt", map_location="cuda")
    lm_head = nn.Linear(lm_w.shape[1], lm_w.shape[0], bias=False, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        lm_head.weight.copy_(lm_w)
    del lm_w
    for p in lm_head.parameters():
        p.requires_grad = False

    emb_w = torch.load(cache_dir / "embed_tokens.pt", map_location="cuda").to(torch.bfloat16)

    val_files = sorted(cache_dir.glob("val_*.pt"))
    train_files = sorted(cache_dir.glob("train_*.pt"))
    D1 = drafter.block_size - 1
    print(f"[data] Loaded {len(train_files)} train + {len(val_files)} val cached tap seqs (D1={D1})", flush=True)

    # Loss-only scalar temperature calibrator (prevents norm-shrinking KL shortcuts)
    loss_log_temp = nn.Parameter(torch.zeros(1, device="cuda", dtype=torch.float32))
    base_params = [p for p in drafter.parameters() if p.requires_grad]
    param_groups = [
        {"params": base_params, "lr": args.lr, "weight_decay": 0.01},
        {"params": [loss_log_temp], "lr": 5e-2, "weight_decay": 0.0},
    ]
    try:
        import bitsandbytes as bnb_opt
        opt = bnb_opt.optim.AdamW8bit(param_groups)
    except Exception:
        opt = torch.optim.AdamW(param_groups)

    # Step-0 Stock baseline across ALL strategies!
    step0 = eval_all_strategies(drafter, lm_head, emb_w, val_files, d_out_mult, d_softcap, "STEP 0 STOCK BASELINE")
    stock_k1 = step0["K1_stock"]
    best_k2 = stock_k1
    best_k2_name = "K1_stock"

    # Weighted sampling over unmask lengths m in 1..min(5, D1-1)
    m_choices = [m for m in (1, 2, 3, 4, 5) if m < D1]
    m_probs = torch.tensor([0.30, 0.30, 0.20, 0.12, 0.08][: len(m_choices)], dtype=torch.float32)
    m_probs = m_probs / m_probs.sum()

    rng = torch.Generator().manual_seed(args.seed + 101)
    order: list[int] = []
    ptr = 0
    t0 = time.time()

    for step in range(1, args.max_steps + 1):
        # Cosine LR schedule with 25-step linear warmup
        if step <= 25:
            lr_mult = step / 25.0
        else:
            prog = (step - 25) / max(1, args.max_steps - 25)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + torch.cos(torch.tensor(prog * 3.14159265)).item())
        opt.param_groups[0]["lr"] = args.lr * lr_mult

        opt.zero_grad(set_to_none=True)
        l1_sum = l2_sum = 0.0

        for _ in range(args.grad_accum):
            if ptr >= len(order):
                order = torch.randperm(len(train_files), generator=rng).tolist()
                ptr = 0
            rec = torch.load(train_files[order[ptr]], map_location="cuda")
            ptr += 1

            taps = rec["taps"]
            x0 = rec["x0"]
            anchors = rec["anchors"]
            t_arg = rec["t_argmax"].long()
            top_ids = rec["top_ids"].long()
            top_probs = rec["top_probs"]
            temp_scale = loss_log_temp.clamp(-2.5, 2.5).exp()

            # Pass 1 (m=0): full block prediction from [anchor, MASK, ..., MASK]
            h1, ctx_kvs = forward_one_pass(drafter, taps, x0, anchors, ctx_kvs=None)
            logits1 = compute_logits(h1, lm_head, d_out_mult, d_softcap)
            loss1 = dflash_distill_loss_topk(logits1 * temp_scale, top_ids, top_probs, t_arg, pos_decay=args.pos_decay)
            del logits1

            # Pass 2 (random unmask prefix m >= 1): exact GT prefix embeddings (zero exposure bias on acceptance path!)
            m_idx = int(torch.multinomial(m_probs, 1, generator=rng).item())
            m = m_choices[m_idx]
            x_m = x0.clone()
            x_m[:, 1 : 1 + m, :] = F.embedding(t_arg[:, :m], emb_w)
            h2, _ = forward_one_pass(drafter, taps, x_m, anchors, ctx_kvs=ctx_kvs)
            # Predict ONLY the still-masked tail slots m..D1-1!
            logits2 = compute_logits(h2[:, m:, :], lm_head, d_out_mult, d_softcap)
            loss2 = dflash_distill_loss_topk(
                logits2 * temp_scale,
                top_ids[:, m:, :],
                top_probs[:, m:, :],
                t_arg[:, m:],
                pos_decay=args.pos_decay,
            )
            del logits2

            loss = args.k1_weight * loss1 + (1.0 - args.k1_weight) * loss2
            (loss / args.grad_accum).backward()
            l1_sum += loss1.item() / args.grad_accum
            l2_sum += loss2.item() / args.grad_accum
            del rec, h1, h2, ctx_kvs

        torch.nn.utils.clip_grad_norm_(base_params, 1.0)
        opt.step()

        if step == 1 or step % args.log_every == 0 or step == args.max_steps:
            dt = time.time() - t0
            tcal = float(loss_log_temp.clamp(-2.5, 2.5).exp().item())
            print(
                f"step {step:4d}/{args.max_steps} ({dt/step:4.2f}s/st) | lr={opt.param_groups[0]['lr']:.2e} | "
                f"loss m=0: {l1_sum:.4f} | m>=1 tail: {l2_sum:.4f} | tcal={tcal:.3f} | "
                f"peak={torch.cuda.max_memory_allocated()/1e9:.1f}GB",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.max_steps:
            res = eval_all_strategies(drafter, lm_head, emb_w, val_files, d_out_mult, d_softcap, f"STEP {step}")
            # Pick best K=2 strategy (ignoring K=3 for best-K2 tracking, and also check K=3 overall!)
            k2_best_k = max((k for k in res if k.startswith("K2_") or k.startswith("K3_")), key=lambda k: res[k])
            if res[k2_best_k] > best_k2:
                best_k2 = res[k2_best_k]
                best_k2_name = k2_best_k
                export_dropin_safetensors(
                    drafter,
                    out_dir / "best",
                    {"step": step, "best_strategy": best_k2_name, "best_tau": round(best_k2, 4), "stock_k1": round(stock_k1, 4), "all_metrics": {k: round(v, 4) for k, v in res.items()}},
                )
                print(f"[BEST SAVED!] step {step}: {best_k2_name} E[tau]={best_k2:.3f} vs Stock K1={stock_k1:.3f} (d={best_k2-stock_k1:+.3f}) -> {out_dir / 'best'}", flush=True)

    print(
        f"\n=== MULTI-STEP DIFFUSION DFLASH-2 COMPLETE! Stock K1={stock_k1:.3f} -> Best={best_k2_name} {best_k2:.3f} (d={best_k2-stock_k1:+.3f}) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
