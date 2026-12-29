"""Ouroboros Residual-Boosted Parallel Causal Self-Repair (RB-PCSR) for DFlash-2.

Gradient-boosting formulation on top of 100% FROZEN Stock DFlash-2 Pass 1:
  - Pass 1 (frozen stock): h1 = norm(DFlash2([anchor, MASK, ..., MASK]))  -> Stock E[tau] = 3.395
  - Pass 2 (causal repair, reuses ctx_kvs for FREE!):
      Input:  x_ar = [e(anchor), e(p_1), ..., e(p_6), e(p_7)]
      h2 = norm(DFlash2_LoRA(x_ar, ctx_kvs)[:, 1:D1])  (causal: pos j sees anchor..p_j -> repairs p_{j+1})
      h_fused = h1[:, 1:] + delta_proj(h2)  (delta_proj is zero-init Linear(H, H)!)
  - At Step 0: delta_proj(h2) == 0 -> BIT-EXACT Stock K=1 (3.395), AND d(loss)/d(delta_proj) != 0 immediately!
  - 100% of Pass-2 LoRA + delta_proj capacity learns ONLY the causal mutual-information delta
    log P(t_{j+1} | ctx, t_1..t_j) - log P(t_{j+1} | ctx) without wasting capacity re-learning Stock Pass 1!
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
    attach_drafter_lora,
    build_rope_cos_sin,
    compute_logits,
    dflash_distill_loss_topk,
    mean_accepted_length,
)
from train_dflash2_pcsr import forward_pass_full, set_lora_enabled


class CausalDeltaHead(nn.Module):
    """Zero-initialized residual causal-correction head fusing Pass-2 causal features onto frozen Pass-1 h1."""
    def __init__(self, hidden_size: int, n_slots: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.zeros_(self.proj.weight)
        # Per-position learned scale initialized to 1.0 (multiplies zero-init proj so step 0 is exact identity!)
        self.pos_scale = nn.Parameter(torch.ones(1, n_slots, 1))

    def forward(self, h1_tail: torch.Tensor, h2_tail: torch.Tensor) -> torch.Tensor:
        return h1_tail + (self.pos_scale.to(h2_tail.dtype) * self.proj(h2_tail))


@torch.no_grad()
def eval_rb_pcsr(
    drafter: LoopedDFlash2Model,
    delta_head: CausalDeltaHead,
    lm_head: nn.Module,
    emb_w: torch.Tensor,
    val_files: list[Path],
    d_out_mult: float,
    d_softcap: float | None,
    tag: str,
) -> dict[str, float]:
    drafter.eval()
    delta_head.eval()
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

        # Pass 1: 100% Frozen Stock DFlash-2
        set_lora_enabled(drafter, False)
        h1, ctx_kvs = forward_pass_full(drafter, taps, x0, anchors, ctx_kvs=None, readout_slice=slice(1, None))
        l1 = compute_logits(h1, lm_head, d_out_mult, d_softcap)
        pred1 = l1.argmax(-1)
        acc("K1_stock", pred1, t_arg)

        # Pass 2..4: Residual-Boosted Causal Self-Repair
        set_lora_enabled(drafter, True)

        # Oracle upper bound (GT prefix)
        x_gt = x0.clone()
        x_gt[:, 1:, :] = F.embedding(t_arg, emb_w)
        h_ora, _ = forward_pass_full(drafter, taps, x_gt, anchors, ctx_kvs=ctx_kvs, readout_slice=slice(1, D1))
        hf_ora = delta_head(h1[:, 1:], h_ora)
        p_ora = pred1.clone()
        p_ora[:, 1:] = compute_logits(hf_ora, lm_head, d_out_mult, d_softcap).argmax(-1)
        acc("Oracle_RB", p_ora, t_arg)

        # Iterative K=2, K=3, K=4
        cur = pred1.clone()
        for kp in (2, 3, 4):
            x_ar = x0.clone()
            x_ar[:, 1:, :] = F.embedding(cur, emb_w)
            hk, _ = forward_pass_full(drafter, taps, x_ar, anchors, ctx_kvs=ctx_kvs, readout_slice=slice(1, D1))
            h_fused = delta_head(h1[:, 1:], hk)
            nxt = cur.clone()
            nxt[:, 1:] = compute_logits(h_fused, lm_head, d_out_mult, d_softcap).argmax(-1)
            cur = nxt
            acc(f"K{kp}_RB", cur, t_arg)

        del rec, h1, ctx_kvs, l1

    set_lora_enabled(drafter, True)
    drafter.train()
    delta_head.train()
    base = totals["K1_stock"]
    print(f"\n=== [HELD-OUT {tag}] (n_val={n_val} seqs, {n_val*16} blocks) ===", flush=True)
    for k, v in totals.items():
        pos_str = [round(x, 2) for x in pos_sums[k]]
        print(f"  {k:12s} | E[tau]={v:.4f} (d={v-base:+.4f}) | pos={pos_str}", flush=True)
    return totals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["muse", "qwen4"], default="qwen4")
    ap.add_argument("--tap-cache-dir", default="/dev/shm/tap_cache_qwen4")
    ap.add_argument("--output-dir", default="/root/qwen4-rb-pcsr-out")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--pos-decay", type=float, default=0.85)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=50)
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

    drafter = LoopedDFlash2Model(dcfg, num_loops=1, init_gate=0.0).to(torch.bfloat16)
    drafter.load_hf_weights(wt_path)
    attach_drafter_lora(drafter, r=args.lora_r, alpha=args.lora_alpha)
    for n, p in drafter.named_parameters():
        p.requires_grad = ("lora_" in n) and (not n.startswith("fc."))
    drafter.cuda()

    D1 = drafter.block_size - 1
    delta_head = CausalDeltaHead(drafter.hidden_size, D1 - 1).to(device="cuda", dtype=torch.bfloat16)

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

    lora_params = [p for p in drafter.parameters() if p.requires_grad]
    head_params = list(delta_head.parameters())
    loss_log_temp = nn.Parameter(torch.zeros(1, device="cuda", dtype=torch.float32))
    print(
        f"=== OUROBOROS RESIDUAL-BOOSTED PCSR ({args.preset.upper()}) ===\n"
        f"Pass-2 LoRA={sum(p.numel() for p in lora_params):,} + DeltaHead={sum(p.numel() for p in head_params):,} "
        f"({(sum(p.numel() for p in lora_params)+sum(p.numel() for p in head_params))*2/1e6:.1f} MB total)",
        flush=True,
    )

    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lr, "weight_decay": 0.01},
        {"params": head_params, "lr": args.head_lr, "weight_decay": 0.01},
        {"params": [loss_log_temp], "lr": 5e-2, "weight_decay": 0.0},
    ])

    step0 = eval_rb_pcsr(drafter, delta_head, lm_head, emb_w, val_files, d_out_mult, d_softcap, "STEP 0 STOCK EXACT")
    stock_k1 = step0["K1_stock"]
    best_tau = stock_k1
    best_name = "K1_stock"

    rng = torch.Generator().manual_seed(args.seed + 101)
    order: list[int] = []
    ptr = 0
    t0 = time.time()

    for step in range(1, args.max_steps + 1):
        if step <= 15:
            lr_mult = step / 15.0
        else:
            prog = (step - 15) / max(1, args.max_steps - 15)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + torch.cos(torch.tensor(prog * 3.14159265)).item())
        opt.param_groups[0]["lr"] = args.lr * lr_mult
        opt.param_groups[1]["lr"] = args.head_lr * lr_mult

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

            # 1. Frozen Stock Pass 1 (ctx_kvs + h1)
            with torch.no_grad():
                set_lora_enabled(drafter, False)
                h1, ctx_kvs = forward_pass_full(drafter, taps, x0, anchors, ctx_kvs=None, readout_slice=slice(1, None))
                l1 = compute_logits(h1[:, 1:], lm_head, d_out_mult, d_softcap)
                loss1 = dflash_distill_loss_topk(l1 * temp_scale.detach(), top_ids[:, 1:], top_probs[:, 1:], t_arg[:, 1:], pos_decay=args.pos_decay)
                del l1

            # 2. Pass 2 Causal Repair fused residually onto frozen h1!
            set_lora_enabled(drafter, True)
            x_ar = x0.clone()
            x_ar[:, 1:, :] = F.embedding(t_arg, emb_w)
            h2, _ = forward_pass_full(drafter, taps, x_ar, anchors, ctx_kvs=ctx_kvs, readout_slice=slice(1, D1))
            h_fused = delta_head(h1[:, 1:], h2)
            logits2 = compute_logits(h_fused, lm_head, d_out_mult, d_softcap)
            loss2 = dflash_distill_loss_topk(
                logits2 * temp_scale,
                top_ids[:, 1:],
                top_probs[:, 1:],
                t_arg[:, 1:],
                pos_decay=args.pos_decay,
            )
            (loss2 / args.grad_accum).backward()
            l1_sum += loss1.item() / args.grad_accum
            l2_sum += loss2.item() / args.grad_accum
            del rec, h1, ctx_kvs, h2, h_fused, logits2

        torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
        opt.step()

        if step == 1 or step % args.log_every == 0 or step == args.max_steps:
            dt = time.time() - t0
            pnorm = float(delta_head.proj.weight.detach().float().norm().item())
            tcal = float(loss_log_temp.clamp(-2.5, 2.5).exp().item())
            print(
                f"step {step:4d}/{args.max_steps} ({dt/step:4.2f}s/st) | loss K1={l1_sum:.4f} -> RB={l2_sum:.4f} (d={l2_sum-l1_sum:+.4f}) | "
                f"|proj|={pnorm:.3f} tcal={tcal:.3f}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.max_steps:
            res = eval_rb_pcsr(drafter, delta_head, lm_head, emb_w, val_files, d_out_mult, d_softcap, f"STEP {step}")
            cand = [k for k in res if k.startswith("K2_") or k.startswith("K3_") or k.startswith("K4_")]
            bk = max(cand, key=lambda k: res[k])
            if res[bk] > best_tau:
                best_tau = res[bk]
                best_name = bk
                save_dir = out_dir / "best"
                save_dir.mkdir(parents=True, exist_ok=True)
                sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in drafter.state_dict().items() if "lora_" in k and not k.startswith("fc.")}
                sd["delta_head.proj.weight"] = delta_head.proj.weight.detach().to(torch.bfloat16).cpu()
                sd["delta_head.pos_scale"] = delta_head.pos_scale.detach().to(torch.bfloat16).cpu()
                save_file(sd, str(save_dir / "rb_pcsr.safetensors"))
                (save_dir / "meta.json").write_text(json.dumps({
                    "step": step, "lora_r": args.lora_r, "lora_alpha": args.lora_alpha,
                    "best_strategy": best_name, "best_tau": round(best_tau, 4),
                    "stock_k1": round(stock_k1, 4), "all_metrics": {k: round(v, 4) for k, v in res.items()},
                }, indent=2), encoding="utf-8")
                print(f"[BEST SAVED!] step {step}: {best_name} E[tau]={best_tau:.4f} vs Stock={stock_k1:.4f} (d={best_tau-stock_k1:+.4f})", flush=True)

    print(
        f"\n=== RB-PCSR COMPLETE! Stock K1={stock_k1:.4f} -> Best={best_name} {best_tau:.4f} (d={best_tau-stock_k1:+.4f}) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
