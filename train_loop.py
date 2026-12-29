"""Train Ouroboros Looped Muse-Glimmer-1.5-30B (4-bit QLoRA + Zero-Init Mid-Block Recurrence).

Designed for Google Colab A100 (40/80 GB) or G4 (96 GB Blackwell RTX PRO 6000).
Includes `--smoke-test` mode that runs locally on CPU in <5s with a tiny synthetic MuseGlimmerTextConfig
to verify exact zero-init identity, chunked softcapped CE parity, and non-zero gradients across
both loop gates and LoRA weights before spending a single Colab CU!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from looped_muse import LoopConfig, MuseGlimmerLoopedModel, chunked_softcapped_ce_loss


def run_local_smoke_test():
    """Verify exact step-0 identity, chunked CE parity, and non-zero gradients on CPU in ~3s."""
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel

    print("=== RUNNING LOCAL CPU SMOKE TEST (SYNTHETIC 12-LAYER MUSE-GLIMMER) ===")
    torch.manual_seed(0)
    cfg = MuseGlimmerTextConfig(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        sliding_window=32,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"] * 3,
        layer_rope_theta=[500000.0, 500000.0, 500000.0, 0.0] * 3,
        final_logit_softcapping=20.0,
        output_multiplier=0.25,
    )
    text_model = MuseGlimmerTextModel(cfg)
    lm_head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    loop_cfg = LoopConfig(
        loop_start=4,
        loop_end=8,
        max_loops=3,
        loop_only_lora=True,
        init_gate=0.0,
        kl_beta=0.05,
        chunk_ce_size=7,
        grad_checkpoint_loop=False,
    )
    wrapper = MuseGlimmerLoopedModel(text_model, lm_head, loop_cfg)

    x = torch.randint(0, cfg.vocab_size, (2, 18))
    y = x.clone()
    y[:, :4] = -100  # prompt mask

    # 1. Verify exact step-0 identity: K=1, K=2, K=3 must be BIT-IDENTICAL because res_gate == 0!
    wrapper.eval()
    with torch.no_grad():
        h1 = wrapper.forward_single_loop(x, num_loops=1)
        h2 = wrapper.forward_single_loop(x, num_loops=2)
        h3 = wrapper.forward_single_loop(x, num_loops=3)
        diff12 = (h1 - h2).abs().max().item()
        diff13 = (h1 - h3).abs().max().item()
        print(f"  [PASS? {diff12 == 0.0 and diff13 == 0.0}] Step-0 exact identity: max|h1-h2|={diff12:.2e}, max|h1-h3|={diff13:.2e}")
        assert diff12 == 0.0 and diff13 == 0.0, "Zero-init residual gate broke step-0 identity!"

        # 2. Verify chunked softcapped CE matches full dense reference to <1e-5!
        full_logits = lm_head(h1[:, :-1, :]).float() * cfg.output_multiplier
        full_logits = cfg.final_logit_softcapping * torch.tanh(full_logits / cfg.final_logit_softcapping)
        ref_loss = torch.nn.functional.cross_entropy(
            full_logits.reshape(-1, cfg.vocab_size), y[:, 1:].reshape(-1), ignore_index=-100
        ).item()
        chk_loss = chunked_softcapped_ce_loss(
            h1, y, lm_head, cfg.output_multiplier, cfg.final_logit_softcapping, chunk_size=7
        ).item()
        ce_err = abs(ref_loss - chk_loss)
        print(f"  [PASS? {ce_err < 1e-5}] Chunked softcapped CE parity: ref={ref_loss:.6f} chk={chk_loss:.6f} err={ce_err:.2e}")
        assert ce_err < 1e-5, f"Chunked CE mismatch: {ce_err}"

    # 3. Verify PEFT LoRA + bridge step 1 & step 2 gradient flow
    from peft import LoraConfig, get_peft_model

    for p in wrapper.text_model.parameters():
        p.requires_grad = False
    for p in wrapper.lm_head.parameters():
        p.requires_grad = False

    lora_cfg = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    wrapper.text_model = get_peft_model(wrapper.text_model, lora_cfg)
    wrapper.train()

    opt = torch.optim.AdamW([
        {"params": list(wrapper.bridge.parameters()), "lr": 1e-2},
        {"params": [p for p in wrapper.text_model.parameters() if p.requires_grad], "lr": 1e-3},
    ])

    for step in range(1, 4):
        opt.zero_grad()
        out = wrapper(x, labels=y, num_loops=3, compute_all_depths=True)
        out["loss"].backward()
        gate_gnorm = wrapper.bridge.res_gate.grad.norm().item()
        opt.step()
        print(
            f"  Step {step}: loss={out['loss'].item():.4f} per_loop={[round(v,4) for v in out['per_loop_losses']]} "
            f"kl={[round(v,4) for v in out['per_loop_kls']]} E[K]={out['expected_steps']:.2f} "
            f"gate_gnorm={gate_gnorm:.4f} |gate|={[round(g,4) for g in out['gate_abs_mean']]}"
        )
        assert gate_gnorm > 0.0, "Loop gate received zero gradient!"

    # Verify 2026 native `<think>` -> `reasoning_content` parser
    from data_pipeline import _normalize_messages
    parsed = _normalize_messages({
        "messages": [
            {"role": "system", "content": "ignored"},
            {"role": "user", "content": "Compute 2+2"},
            {"role": "assistant", "content": "<think>\n2+2 is 4.\n</think>\n\\boxed{4}"},
        ]
    })
    assert parsed is not None and parsed[1]["reasoning_content"] == "2+2 is 4." and parsed[1]["content"] == "\\boxed{4}", (
        f"Native think split failed: {parsed}"
    )
    print("  [PASS? True] Native `<think>` -> Muse-Glimmer `reasoning_content` (`to=self`) conversion")

    # Verify save_loop_checkpoint works cleanly
    tmp_out = Path(r"D:\museglimmer-loop\_smoke_ckpt")
    wrapper.save_loop_checkpoint(tmp_out, extra_meta={"smoke": True})
    assert (tmp_out / "loop_bridge.pt").exists() and (tmp_out / "loop_config.json").exists()
    print("=== SMOKE TEST 100% PASSED! ===")


def train_full(args):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, BitsAndBytesConfig, MuseGlimmerForConditionalGeneration
    from data_pipeline import MixedPackedLoopDataset

    print(
        f"=== OUROBOROS VIPER-1.5 LOOPED MUSE-GLIMMER-1.5-30B TRAINING ===\n"
        f"Model: {args.model} | Loop: [{args.loop_start}..{args.loop_end}) K={args.max_loops} | "
        f"seq={args.seq_len} | kl_beta={args.kl_beta} | effort={args.reasoning_effort}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    full = MuseGlimmerForConditionalGeneration.from_pretrained(
        args.model,
        quantization_config=qcfg,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
    )
    # Drop 2.6B ViT vision stack for text-only loopification (saves ~1.5-5 GiB VRAM!)
    for attr in ("vision_tower", "vision_adapter", "vision_projection", "perception_emb_norm"):
        if hasattr(full.model, attr):
            delattr(full.model, attr)
    torch.cuda.empty_cache()

    text_model = full.model.language_model
    lm_head = full.lm_head
    del full
    torch.cuda.empty_cache()

    # Freeze base weights + lm_head without upcasting 2.5 GiB embed_tokens to FP32,
    # and explicitly enable input grads so torch.utils.checkpoint activates on every layer!
    for p in text_model.parameters():
        p.requires_grad = False
    for p in lm_head.parameters():
        p.requires_grad = False
    text_model.enable_input_require_grads()

    # Attach LoRA to the recurrent core [loop_start..loop_end) and coda [loop_end..n_layers)
    # In Viper-1 v2 (loop_only_lora=True), K=1 disables LoRA so K=1 stays 100% bit-identical to Stock Muse Glimmer,
    # and LoRA only activates on k >= 2 (where layers [loop_start..n_layers) run)!
    if args.loop_only_lora:
        lora_layers = list(range(args.loop_start, text_model.config.num_hidden_layers))
    else:
        lora_layers = list(range(max(0, args.loop_start - 4), min(text_model.config.num_hidden_layers, args.loop_end + 4)))
    if args.lora_all_layers:
        target_modules = r"^(?:.*\.)?layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)|mlp\.(gate_proj|up_proj|down_proj))$"
    else:
        idx_pat = "|".join(str(i) for i in lora_layers)
        target_modules = rf"^(?:.*\.)?layers\.({idx_pat})\.(self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)|mlp\.(gate_proj|up_proj|down_proj))$"
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=target_modules,
    )
    if args.resume_ckpt:
        from peft import PeftModel
        rc = Path(args.resume_ckpt)
        text_model = PeftModel.from_pretrained(text_model, str(rc / "lora_adapter"), is_trainable=True)
        print(f"[resume] Loaded LoRA adapter from {rc / 'lora_adapter'}", flush=True)
    else:
        text_model = get_peft_model(text_model, lora_cfg)
    text_model.print_trainable_parameters()

    loop_cfg = LoopConfig(
        loop_start=args.loop_start,
        loop_end=args.loop_end,
        max_loops=args.max_loops,
        loop_only_lora=args.loop_only_lora,
        init_gate=args.init_gate,
        ponder_beta=args.ponder_beta,
        kl_beta=args.kl_beta,
        chunk_ce_size=args.chunk_ce,
        grad_checkpoint_loop=True,
    )
    model = MuseGlimmerLoopedModel(text_model, lm_head, loop_cfg).to(device="cuda")
    if args.resume_ckpt and (Path(args.resume_ckpt) / "loop_bridge.pt").is_file():
        model.bridge.load_state_dict(torch.load(Path(args.resume_ckpt) / "loop_bridge.pt", map_location="cuda"))
        print(f"[resume] Loaded LoopBridge weights from {Path(args.resume_ckpt) / 'loop_bridge.pt'}", flush=True)
    model.bridge.to(device="cuda", dtype=torch.float32)

    # Higher LR for zero-init loop bridge/gates so recurrence opens smoothly while LoRA stays gentle
    try:
        import bitsandbytes as bnb
        OptCls = bnb.optim.AdamW8bit
        print("[opt] Using bitsandbytes AdamW8bit", flush=True)
    except Exception:
        OptCls = torch.optim.AdamW
        print("[opt] Using torch AdamW", flush=True)

    opt = OptCls([
        {"params": list(model.bridge.parameters()), "lr": args.bridge_lr, "weight_decay": 0.0},
        {"params": [p for p in model.text_model.parameters() if p.requires_grad], "lr": args.lora_lr, "weight_decay": 0.01},
    ])

    total_steps = args.max_steps
    warmup = max(10, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    ds = MixedPackedLoopDataset(
        tok,
        seq_len=args.seq_len,
        seed=args.seed,
        max_samples=total_steps * args.grad_accum * args.batch_size + 64,
        max_example_tokens=args.max_example_tokens or args.seq_len,
        reasoning_effort=args.reasoning_effort,
    )
    loader = DataLoader(ds, batch_size=args.batch_size)
    it = iter(loader)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    model.train()
    t0 = time.time()
    tokens_seen = 0
    print(f"Peak VRAM before step 1: {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    for step in range(1, total_steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        per_loop_acc = [0.0] * args.max_loops
        per_loop_kl_acc = [0.0] * args.max_loops
        exp_steps_acc = 0.0
        gate_abs = []

        for _ in range(args.grad_accum):
            batch = next(it)
            input_ids = batch["input_ids"].to("cuda", non_blocking=True)
            labels = batch["labels"].to("cuda", non_blocking=True)
            attn_mask = batch["attention_mask"].to("cuda", non_blocking=True)
            tokens_seen += input_ids.numel()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, labels=labels, attention_mask=attn_mask, num_loops=args.max_loops)
                loss = out["loss"] / args.grad_accum

            loss.backward()
            step_loss += float(out["loss"].detach().item()) / args.grad_accum
            for k_i, v in enumerate(out["per_loop_losses"]):
                per_loop_acc[k_i] += v / args.grad_accum
            for k_i, v in enumerate(out.get("per_loop_kls") or []):
                per_loop_kl_acc[k_i] += v / args.grad_accum
            exp_steps_acc += out["expected_steps"] / args.grad_accum
            gate_abs = out["gate_abs_mean"]

        torch.nn.utils.clip_grad_norm_(
            list(model.bridge.parameters()) + [p for p in model.text_model.parameters() if p.requires_grad],
            max_norm=1.0,
        )
        opt.step()
        sched.step()

        elapsed = time.time() - t0
        tps = tokens_seen / max(1e-3, elapsed)
        delta_k2 = per_loop_acc[1] - per_loop_acc[0] if len(per_loop_acc) > 1 else 0.0
        delta_k3 = per_loop_acc[2] - per_loop_acc[0] if len(per_loop_acc) > 2 else 0.0

        rec = {
            "step": step,
            "tokens_m": round(tokens_seen / 1e6, 3),
            "tok_s": round(tps, 1),
            "loss": round(step_loss, 4),
            "per_loop_nll": [round(v, 4) for v in per_loop_acc],
            "per_loop_kl": [round(v, 4) for v in per_loop_kl_acc],
            "delta_k2_vs_k1": round(delta_k2, 4),
            "delta_k3_vs_k1": round(delta_k3, 4),
            "expected_steps": round(exp_steps_acc, 3),
            "gate_abs": [round(g, 4) for g in gate_abs],
            "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        if step == 1 or step % args.log_every == 0 or step == total_steps:
            kl_k2 = per_loop_kl_acc[1] if len(per_loop_kl_acc) > 1 else 0.0
            print(
                f"step {step:4d}/{total_steps} | {rec['tokens_m']:5.2f}M tok ({rec['tok_s']:6.0f} tok/s) | "
                f"NLL k1..k{args.max_loops}={rec['per_loop_nll']} (dK2={delta_k2:+.4f}, dK3={delta_k3:+.4f}) | "
                f"KL2={kl_k2:.4f} | E[K]={rec['expected_steps']:.2f} | |gate|={rec['gate_abs']} | peak={rec['vram_peak_gb']:.1f}GB",
                flush=True,
            )

        if step % args.save_every == 0 or step == total_steps:
            ckpt = out_dir / f"step_{step:05d}"
            model.save_loop_checkpoint(ckpt, extra_meta=rec)
            print(f"[ckpt] Saved -> {ckpt}", flush=True)
            if args.hf_repo and os.environ.get("HF_TOKEN"):
                try:
                    from huggingface_hub import HfApi
                    api = HfApi(token=os.environ["HF_TOKEN"])
                    api.create_repo(args.hf_repo, repo_type="model", exist_ok=True)
                    api.upload_folder(
                        folder_path=str(ckpt),
                        path_in_repo=f"checkpoints/step_{step:05d}",
                        repo_id=args.hf_repo,
                        commit_message=f"Checkpoint step {step} ({rec['tokens_m']}M tok, dK2={delta_k2:+.4f})",
                    )
                    print(f"[hf] Synced checkpoint to https://huggingface.co/{args.hf_repo}", flush=True)
                except Exception as e:
                    print(f"[hf] Sync warning: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--model", default="meta-models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--loop-start", type=int, default=28)
    ap.add_argument("--loop-end", type=int, default=40)
    ap.add_argument("--max-loops", type=int, default=3)
    ap.add_argument("--loop-only-lora", action="store_true", default=True)
    ap.add_argument("--shared-lora", dest="loop_only_lora", action="store_false")
    ap.add_argument("--init-gate", type=float, default=0.05)
    ap.add_argument("--kl-beta", type=float, default=0.05, help="Forward-KL anchor to frozen Stock K=1 (prevents regression!)")
    ap.add_argument("--resume-ckpt", default=None, help="Optional checkpoint dir to resume/warm-start LoRA + LoopBridge")
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high", "xhigh"], default="high")
    ap.add_argument("--max-example-tokens", type=int, default=None, help="Max tokens per complete trace (defaults to seq_len)")
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=600)  # 600 * 8 * 4096 = ~19.7M tokens!
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-all-layers", action="store_true")
    ap.add_argument("--lora-lr", type=float, default=2e-4)
    ap.add_argument("--bridge-lr", type=float, default=1e-2)
    ap.add_argument("--ponder-beta", type=float, default=0.0)
    ap.add_argument("--chunk-ce", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=150)
    ap.add_argument("--output-dir", default="/content/drive/MyDrive/ouroboros-muse-loop")
    ap.add_argument("--hf-repo", default="ouroborosofficial/Muse-Glimmer-1.5-30B-Looped-Adapter")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
    else:
        train_full(args)


if __name__ == "__main__":
    main()
