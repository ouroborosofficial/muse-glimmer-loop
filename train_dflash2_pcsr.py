"""Ouroboros Parallel Causal Self-Repair (PCSR) for DFlash-2 (K=2, K=3, K=4).

Key Insight (Zero-Exposure-Bias Boundary Repair Theorem):
  - Pass 1 (100% FROZEN stock DFlash-2): [e(anchor), e(MASK), ..., e(MASK)] -> predicts draft [p_1..p_7].
  - Pass 2 (Causal Self-Repair, reuses ctx_kvs for FREE!):
      Input:  x_ar = [e(anchor), e(p_1), e(p_2), ..., e(p_6), e(p_7)]  (standard causal next-token alignment!)
      Output: readout h2[:, 0:7] where position j (RoPE pos a+j) causally attends ONLY to
              [ctx[lo..a-1], e(anchor), e(p_1), ..., e(p_j)] and predicts token a+j+1 (no label leakage!).
  - At the EXACT first error position k of Pass 1 (where p_1==gt_1, ..., p_{k-1}==gt_{k-1} and p_k!=gt_k),
    position k-1 receives the 100% ERROR-FREE ground-truth prefix [e(anchor), e(gt_1), ..., e(gt_{k-1})]
    and repairs p_k in a single parallel 5-layer forward pass!
  - Pass 3 then sees the repaired p_k and repairs p_{k+1} in parallel, and so on!

Uses a tiny dedicated Pass-2 LoRA adapter (r=32) on the frozen stock DFlash-2 layers (with zero Pass-1 interference),
and optionally tests shared-weight fine-tuning too. Evaluates exact held-out E[tau] for K=1, K=2, K=3, K=4!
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
    LoRALinear,
    attach_drafter_lora,
    build_rope_cos_sin,
    compute_logits,
    dflash_distill_loss_topk,
    mean_accepted_length,
)


def set_lora_enabled(model: nn.Module, enabled: bool):
    """Toggle Pass-2 LoRA on/off cleanly without cloning base weights."""
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            if enabled:
                if hasattr(mod, "_saved_scale"):
                    mod.scale = mod._saved_scale
            else:
                if not hasattr(mod, "_saved_scale"):
                    mod._saved_scale = mod.scale
                mod.scale = 0.0


def forward_pass_full(
    drafter: LoopedDFlash2Model,
    taps: torch.Tensor,
    x_in: torch.Tensor,
    anchors: list[int],
    ctx_kvs=None,
    readout_slice: slice = slice(1, None),
):
    """Run 5-layer DFlash-2 forward pass, returning norm(h[:, readout_slice, :]) and ctx_kvs."""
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
    return drafter.norm(h[:, readout_slice, :]), ctx_kvs


@torch.no_grad()
def eval_pcsr(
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
        t_arg = rec["t_argmax"].long()  # [M, D1]
        x0 = rec["x0"]                  # [M, B, H]
        taps = rec["taps"]
        anchors = rec["anchors"]

        # Pass 1: 100% Frozen Stock DFlash-2 (LoRA OFF)
        set_lora_enabled(drafter, False)
        h1, ctx_kvs_stock = forward_pass_full(drafter, taps, x0, anchors, ctx_kvs=None, readout_slice=slice(1, None))
        l1 = compute_logits(h1, lm_head, d_out_mult, d_softcap)
        pred1 = l1.argmax(-1)  # [M, D1]
        acc("K1_stock", pred1, t_arg)

        # Pass 2..4: Causal Self-Repair (LoRA ON, reuses ctx_kvs_stock!)
        set_lora_enabled(drafter, True)

        # Oracle upper bound: feed exact GT [anchor, gt_1..gt_7], read h2[:, 0:D1] (causal: pos j sees anchor..gt_j -> predicts gt_{j+1})
        x_gt = x0.clone()
        x_gt[:, 1:, :] = F.embedding(t_arg, emb_w)
        h_ora, _ = forward_pass_full(drafter, taps, x_gt, anchors, ctx_kvs=ctx_kvs_stock, readout_slice=slice(0, D1))
        l_ora = compute_logits(h_ora, lm_head, d_out_mult, d_softcap)
        p_ora = pred1.clone()
        p_ora[:, 1:] = l_ora[:, 1:].argmax(-1)
        acc("Oracle_AR_pure", p_ora, t_arg)

        # Iterative Parallel Causal Self-Repair: K=2, K=3, K=4 (pure replacement + logit blend!)
        for blend_name, alpha in (("pure", 1.0), ("blend70", 0.70), ("blend50", 0.50)):
            cur = pred1.clone()
            for k_pass in (2, 3, 4):
                x_ar = x0.clone()
                x_ar[:, 1:, :] = F.embedding(cur, emb_w)
                hk, _ = forward_pass_full(drafter, taps, x_ar, anchors, ctx_kvs=ctx_kvs_stock, readout_slice=slice(0, D1))
                lk = compute_logits(hk, lm_head, d_out_mult, d_softcap)
                if alpha < 1.0:
                    comb_logits = (1.0 - alpha) * l1[:, 1:] + alpha * lk[:, 1:]
                else:
                    comb_logits = lk[:, 1:]
                nxt = cur.clone()
                nxt[:, 1:] = comb_logits.argmax(-1)
                cur = nxt
                if blend_name == "pure" or k_pass in (2, 3):
                    acc(f"K{k_pass}_{blend_name}", cur, t_arg)

        del rec, h1, ctx_kvs_stock, l1, h_ora, l_ora

    set_lora_enabled(drafter, True)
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
    ap.add_argument("--output-dir", default="/root/qwen4-pcsr-out")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--pos-decay", type=float, default=0.85)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=75)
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

    print(f"=== OUROBOROS PARALLEL CAUSAL SELF-REPAIR (PCSR) DFLASH-2 ({args.preset.upper()}) ===", flush=True)
    print(f"Drafter: {drafter_id} | Pass-2 LoRA r={args.lora_r} alpha={args.lora_alpha} | lr={args.lr} | steps={args.max_steps}", flush=True)

    drafter = LoopedDFlash2Model(dcfg, num_loops=1, init_gate=0.0).to(torch.bfloat16)
    drafter.load_hf_weights(wt_path)
    # Wrap ONLY block-pass projections (q, o, gate, up, down, k, v, conv projections) — NOT fc (ctx_kvs stays 100% stock!)
    n_wrapped = attach_drafter_lora(drafter, r=args.lora_r, alpha=args.lora_alpha)
    # Ensure fc stays unwrapped / frozen so ctx_kvs is 100% shared bit-for-bit with Stock Pass 1!
    for n, p in drafter.named_parameters():
        if "lora_" in n and not n.startswith("fc."):
            p.requires_grad = True
        else:
            p.requires_grad = False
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
    lora_params = [p for p in drafter.parameters() if p.requires_grad]
    print(f"[PCSR] Wrapped {n_wrapped} mats | Trainable Pass-2 LoRA params: {sum(p.numel() for p in lora_params):,} ({sum(p.numel()*2 for p in lora_params)/1e6:.1f} MB)", flush=True)

    loss_log_temp = nn.Parameter(torch.zeros(1, device="cuda", dtype=torch.float32))
    param_groups = [
        {"params": lora_params, "lr": args.lr, "weight_decay": 0.01},
        {"params": [loss_log_temp], "lr": 5e-2, "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(param_groups)

    # Pre-cache stock ctx_kvs? Fast enough to compute on the fly with torch.no_grad() (~2ms/seq)!
    step0 = eval_pcsr(drafter, lm_head, emb_w, val_files, d_out_mult, d_softcap, "STEP 0 STOCK BASELINE")
    stock_k1 = step0["K1_stock"]
    best_tau = stock_k1
    best_name = "K1_stock"

    rng = torch.Generator().manual_seed(args.seed + 101)
    order: list[int] = []
    ptr = 0
    t0 = time.time()

    for step in range(1, args.max_steps + 1):
        if step <= 20:
            lr_mult = step / 20.0
        else:
            prog = (step - 20) / max(1, args.max_steps - 20)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + torch.cos(torch.tensor(prog * 3.14159265)).item())
        opt.param_groups[0]["lr"] = args.lr * lr_mult

        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0

        for _ in range(args.grad_accum):
            if ptr >= len(order):
                order = torch.randperm(len(train_files), generator=rng).tolist()
                ptr = 0
            rec = torch.load(train_files[order[ptr]], map_location="cuda")
            ptr += 1

            taps = rec["taps"]
            x0 = rec["x0"]
            anchors = rec["anchors"]
            t_arg = rec["t_argmax"].long()      # [M, D1]
            top_ids = rec["top_ids"].long()     # [M, D1, K]
            top_probs = rec["top_probs"]        # [M, D1, K]

            # 1. Compute frozen Stock ctx_kvs (exact shared context KV with Pass 1!)
            with torch.no_grad():
                set_lora_enabled(drafter, False)
                pos_ctx = torch.arange(taps.shape[0], device=taps.device, dtype=torch.long)
                cos_ctx, sin_ctx = build_rope_cos_sin(pos_ctx, drafter.head_dim, drafter.rope_theta, taps.device)
                ctx = drafter.hidden_norm(drafter.fc(taps))
                ctx_kvs = [layer.project_ctx_kv(ctx, cos_ctx, sin_ctx) for layer in drafter.layers]

            # 2. Causal Self-Repair Pass 2 (LoRA ON!): x_ar = [e(anchor), e(gt_1), ..., e(gt_7)]
            #    Readout h2[:, 1:D1] -> pos j (1..6) causally sees [ctx, anchor, gt_1..gt_j] and predicts gt_{j+1}!
            set_lora_enabled(drafter, True)
            x_ar = x0.clone()
            x_ar[:, 1:, :] = F.embedding(t_arg, emb_w)
            h2, _ = forward_pass_full(drafter, taps, x_ar, anchors, ctx_kvs=ctx_kvs, readout_slice=slice(1, D1))
            temp_scale = loss_log_temp.clamp(-2.5, 2.5).exp()
            logits2 = compute_logits(h2, lm_head, d_out_mult, d_softcap)  # [M, D1-1, V] predicting slots 1..D1-1 (pos 2..7)!
            loss = dflash_distill_loss_topk(
                logits2 * temp_scale,
                top_ids[:, 1:, :],
                top_probs[:, 1:, :],
                t_arg[:, 1:],
                pos_decay=args.pos_decay,
            )
            (loss / args.grad_accum).backward()
            loss_sum += loss.item() / args.grad_accum
            del rec, ctx_kvs, h2, logits2

        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()

        if step == 1 or step % args.log_every == 0 or step == args.max_steps:
            dt = time.time() - t0
            tcal = float(loss_log_temp.clamp(-2.5, 2.5).exp().item())
            print(
                f"step {step:4d}/{args.max_steps} ({dt/step:4.2f}s/st) | lr={opt.param_groups[0]['lr']:.2e} | "
                f"PCSR loss={loss_sum:.4f} | tcal={tcal:.3f} | peak={torch.cuda.max_memory_allocated()/1e9:.1f}GB",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.max_steps:
            res = eval_pcsr(drafter, lm_head, emb_w, val_files, d_out_mult, d_softcap, f"STEP {step}")
            cand_keys = [k for k in res if k.startswith("K2_") or k.startswith("K3_") or k.startswith("K4_")]
            bk = max(cand_keys, key=lambda k: res[k])
            if res[bk] > best_tau:
                best_tau = res[bk]
                best_name = bk
                save_dir = out_dir / "best_lora"
                save_dir.mkdir(parents=True, exist_ok=True)
                lora_sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in drafter.state_dict().items() if "lora_" in k and not k.startswith("fc.")}
                save_file(lora_sd, str(save_dir / "pcsr_lora.safetensors"))
                (save_dir / "meta.json").write_text(json.dumps({
                    "step": step, "lora_r": args.lora_r, "lora_alpha": args.lora_alpha,
                    "best_strategy": best_name, "best_tau": round(best_tau, 4),
                    "stock_k1": round(stock_k1, 4), "all_metrics": {k: round(v, 4) for k, v in res.items()},
                }, indent=2), encoding="utf-8")
                print(f"[BEST SAVED!] step {step}: {best_name} E[tau]={best_tau:.3f} vs Stock K1={stock_k1:.3f} (d={best_tau-stock_k1:+.3f}) -> {save_dir}", flush=True)

    print(
        f"\n=== PCSR COMPLETE! Stock K1={stock_k1:.3f} -> Best={best_name} {best_tau:.3f} (d={best_tau-stock_k1:+.3f}) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
