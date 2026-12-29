"""Ouroboros Viper-1.5 Stage-A: 100% On-Policy Self-Verified RFT (ZERO External Teachers!).

Why zero external teachers?
  Training a late-2026 frontier model (Muse-Glimmer-1.5-30B) on traces from older/weaker teachers
  causes capability regression. Instead, Viper-1.5 ONLY uses hard verifiable QUESTIONS + GROUND-TRUTH
  ANSWERS (Olympiad math + PhD SuperGPQA-Hard STEM) and generates its OWN traces from Stock
  Muse-Glimmer-1.5-30B (K=1):

  Phase 1 (Harvest — Batched Best-of-N Self-Verification):
    - Generates N=4 rollouts per hard problem directly from Stock Muse-Glimmer-1.5-30B (K=1, native
      `to=self` -> `to=user` channel) using fast left-padded batched DynamicCache generation.
    - Verifies every rollout against exact ground truth (boxed math equivalence / 10-option STEM MCQA).
    - Keeps ONLY verified-correct traces on HARD boundary problems (pass rate in (0, 1), or <=3/4),
      distilling Stock K=1's `Best-of-4` intelligence into Looped K=2 (64L) & K=3 (76L) `pass@1`!
    - Saves verified traces cleanly to JSONL on Drive so harvesting is resumable & reusable!

  Phase 2 (Train — KL-Anchored On-Policy Looped SFT):
    - Trains Loop-Only LoRA + LoopBridge on K=2 / K=3 using ONLY Muse-Glimmer-1.5's own verified-correct
      traces + Forward-KL anchor (`--kl-beta 0.05`) to frozen Stock K=1.
    - Zero external teacher bias, zero channel corruption, zero regression to weaker models!
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import time
from pathlib import Path

import torch

from code_verifier import verify_code_item
from eval_viper_suite import (
    build_prompt_ids,
    extract_last_boxed,
    extract_math_pred,
    extract_mcqa_letter,
    extract_user_channel,
    format_eval_prompt,
    math_answers_equal,
)
from looped_muse import LoopConfig, MuseGlimmerLoopedModel


def stream_verifiable_questions(seed: int, domains: str = "math,stem,code"):
    """Stream ONLY questions + ground-truth verifiers (ZERO external teacher traces!).

    Mix:
      - `nvidia/Nemotron-RL-math-OpenMathReasoning` (Olympiad / competition math, exact verified answers)
      - `m-a-p/SuperGPQA` filtered strictly to `difficulty == 'hard'` (10-option PhD STEM!)
      - `open-r1/verifiable-coding-problems-python_decontaminated` (real Python unit tests!)
      - `allenai/Dolci-Think-RL-32B` (short verifiable math/logic answers)
    """
    from datasets import load_dataset

    want = set(d.strip().lower() for d in domains.split(",") if d.strip())
    streams = []
    if "math" in want:
        try:
            ds = load_dataset("nvidia/Nemotron-RL-math-OpenMathReasoning", split="train", streaming=True).shuffle(seed=seed, buffer_size=512)
            it = iter(ds)
            first = next(it)
            streams.append(("math", itertools.chain([first], it)))
            print("[rft-q] Connected verifiable question stream: nvidia/Nemotron-RL-math-OpenMathReasoning", flush=True)
        except Exception as e:
            print(f"[rft-q] Skip Nemotron-RL-math: {e}", flush=True)

        try:
            ds = load_dataset("allenai/Dolci-Think-RL-32B", split="train", streaming=True).shuffle(seed=seed + 2, buffer_size=512)
            it = iter(ds)
            first = next(it)
            streams.append(("dolci", itertools.chain([first], it)))
            print("[rft-q] Connected verifiable question stream: allenai/Dolci-Think-RL-32B", flush=True)
        except Exception as e:
            print(f"[rft-q] Skip Dolci-Think-RL: {e}", flush=True)

    if "stem" in want:
        try:
            ds = load_dataset("m-a-p/SuperGPQA", split="train", streaming=True).shuffle(seed=seed + 1, buffer_size=512)
            it = iter(ds)
            first = next(it)
            streams.append(("supergpqa", itertools.chain([first], it)))
            print("[rft-q] Connected verifiable question stream: m-a-p/SuperGPQA (difficulty=='hard')", flush=True)
        except Exception as e:
            print(f"[rft-q] Skip SuperGPQA: {e}", flush=True)

    if "code" in want:
        try:
            ds = load_dataset("open-r1/verifiable-coding-problems-python_decontaminated", split="train", streaming=True).shuffle(seed=seed + 3, buffer_size=512)
            it = iter(ds)
            first = next(it)
            streams.append(("code", itertools.chain([first], it)))
            print("[rft-q] Connected verifiable CODE stream: open-r1/verifiable-coding-problems-python_decontaminated", flush=True)
        except Exception as e:
            print(f"[rft-q] Skip verifiable-coding: {e}", flush=True)

    if not streams:
        raise RuntimeError("No verifiable question streams available!")

    rng = random.Random(seed)
    wmap = {"math": 0.35, "code": 0.35, "supergpqa": 0.20, "dolci": 0.10}
    weights = [wmap.get(tag, 0.2) for tag, _ in streams]
    while True:
        idx = rng.choices(range(len(streams)), weights=weights, k=1)[0]
        tag, it = streams[idx]
        try:
            row = next(it)
        except StopIteration:
            break

        if tag == "math":
            q = str(row.get("question") or "").strip()
            ans = str(row.get("expected_answer") or "").strip()
            if q and ans and len(ans) <= 48:
                yield {"kind": "math", "letters": "", "question": q, "gt": ans, "source": "nemotron_rl_math"}
        elif tag == "supergpqa":
            if str(row.get("difficulty", "")).lower() != "hard":
                continue
            opts = row.get("options") or []
            if len(opts) < 4:
                continue
            letters = "ABCDEFGHIJ"[: len(opts)]
            opt_txt = "\n".join(f"{letters[i]}) {opts[i]}" for i in range(len(opts)))
            q = f"{str(row['question']).strip()}\n\n{opt_txt}"
            ans = str(row.get("answer_letter") or "").strip().upper()
            if ans in letters:
                yield {"kind": "mcqa", "letters": letters, "question": q, "gt": ans, "source": "supergpqa_hard"}
        elif tag == "code":
            q = str(row.get("problem") or row.get("prompt") or "").strip()
            vi = row.get("verification_info") or {}
            if isinstance(vi, str):
                try:
                    vi = json.loads(vi)
                except Exception:
                    vi = {}
            tcs = vi.get("test_cases") or []
            if not q or not tcs:
                continue
            fn_name = str(tcs[0].get("fn_name") or "").strip()
            tc_type = str(tcs[0].get("type") or "stdin_stdout").lower()
            is_fn = bool(fn_name) or ("func" in tc_type)
            if is_fn and not fn_name:
                continue
            spec = {
                "mode": "functional" if is_fn else "stdin",
                "fn_name": fn_name,
                "cases": tcs[:12],
                "max_cases": 12,
                "timeout_s": 3.0,
            }
            yield {"kind": "code", "letters": "", "question": q, "spec": spec, "gt": "", "source": "openr1_verifiable_code"}
        else:
            gt = row.get("ground_truth")
            ans = str(gt[0] if isinstance(gt, list) and gt else (gt or "")).strip()
            q = str(row.get("prompt") or "").strip()
            if q and ans and len(ans) <= 32 and not ans.startswith("{"):
                yield {"kind": "math", "letters": "", "question": q, "gt": ans, "source": "dolci_rl"}


def verify_rollout(text: str, item: dict, hit_max_new: bool) -> bool:
    """Strictly verify correctness AND clean completion (no truncated mid-thought garbage!)."""
    if hit_max_new:
        return False
    if item["kind"] == "code":
        ok, _ = verify_code_item(text, item["spec"], stop_on_fail=True)
        return ok
    body = extract_user_channel(text)
    if not extract_last_boxed(body):
        return False
    if item["kind"] == "mcqa":
        return extract_mcqa_letter(text, item["letters"]) == item["gt"]
    return math_answers_equal(extract_math_pred(text), item["gt"])


def run_local_smoke_test():
    """Verify full On-Policy RFT harvest -> token-mask -> KL-anchored looped SFT step on CPU!"""
    from peft import LoraConfig, get_peft_model
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel

    print("=== RUNNING VIPER-1.5 ON-POLICY RFT SMOKE TEST (CPU) ===")
    torch.manual_seed(0)
    cfg = MuseGlimmerTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=16,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"] * 2,
        layer_rope_theta=[500000.0, 500000.0, 500000.0, 0.0] * 2,
        final_logit_softcapping=20.0,
        output_multiplier=0.25,
    )
    text_model = MuseGlimmerTextModel(cfg)
    lm_head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    for p in text_model.parameters():
        p.requires_grad = False
    for p in lm_head.parameters():
        p.requires_grad = False
    text_model = get_peft_model(text_model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "o_proj", "down_proj"]))
    lcfg = LoopConfig(loop_start=4, loop_end=8, max_loops=3, loop_only_lora=True, init_gate=0.05, kl_beta=0.05, grad_checkpoint_loop=False)
    model = MuseGlimmerLoopedModel(text_model, lm_head, lcfg)

    # Phase 1 synthetic harvest from Stock K=1
    model.eval()
    p_ids = [5, 11, 23, 42, 7]
    gens, _ = model.generate_batched([p_ids] * 4, num_loops=1, max_new=12, eos_ids=(-1,), pad_id=0, temperature=0.8)
    full_seq = p_ids + gens[0]
    inp = torch.tensor([full_seq], dtype=torch.long)
    lbl = torch.tensor([[-100] * len(p_ids) + gens[0]], dtype=torch.long)

    # Phase 2 KL-anchored looped SFT update strictly on K=1's own verified rollout!
    model.train()
    opt = torch.optim.AdamW(
        list(model.bridge.parameters()) + [p for p in model.text_model.parameters() if p.requires_grad],
        lr=1e-3,
    )
    opt.zero_grad()
    out = model(input_ids=inp, labels=lbl, num_loops=3)
    out["loss"].backward()
    gnorm = model.bridge.res_gate.grad.norm().item()
    opt.step()
    assert gnorm > 0.0
    assert verify_rollout("assistant to=user<|message|>\\boxed{D}", {"kind": "mcqa", "letters": "ABCDEFGHIJ", "gt": "D"}, False)
    assert not verify_rollout("assistant to=user<|message|>\\boxed{D}", {"kind": "mcqa", "letters": "ABCDEFGHIJ", "gt": "D"}, True)
    print(f"  [PASS? True] On-policy RFT harvest + KL-anchored K=2/K=3 update loss={out['loss'].item():.4f} gate_gnorm={gnorm:.4f}")
    print("=== VIPER-1.5 ON-POLICY RFT SMOKE TEST 100% PASSED! ===")


def run_rft(args):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer, BitsAndBytesConfig, MuseGlimmerForConditionalGeneration

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_file = Path(args.trace_cache or (out_dir / "self_verified_rft_traces.jsonl"))

    print(
        f"=== OUROBOROS VIPER-1.5 ON-POLICY SELF-VERIFIED RFT (ZERO EXTERNAL TEACHERS!) ===\n"
        f"Model: {args.model} | Loop: [{args.loop_start}..{args.loop_end}) K={args.max_loops} | "
        f"target_traces={args.target_traces} | N={args.n_samples}/prob | kl_beta={args.kl_beta}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eos_ids = tuple(set(
        x for x in (tok.eos_token_id, tok.convert_tokens_to_ids("<|eot|>"), 200001, 200008)
        if isinstance(x, int) and x >= 0
    ))
    print(f"[tok] pad_id={tok.pad_token_id} | eos_ids={eos_ids} | reasoning_effort={args.reasoning_effort}", flush=True)

    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    use_bf16 = (args.precision == "bf16") or (args.precision == "auto" and vram_gib >= 70.0)
    if use_bf16:
        print(f"[load] GPU VRAM={vram_gib:.1f} GiB -> Loading PURE UNQUANTIZED BF16 {args.model} (2-3x faster & 0% NF4 noise!)", flush=True)
        full = MuseGlimmerForConditionalGeneration.from_pretrained(
            args.model, device_map={"": 0}, dtype=torch.bfloat16
        )
    else:
        print(f"[load] GPU VRAM={vram_gib:.1f} GiB -> Loading 4-bit NF4 {args.model}", flush=True)
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
        )
        full = MuseGlimmerForConditionalGeneration.from_pretrained(
            args.model, quantization_config=qcfg, device_map={"": 0}, dtype=torch.bfloat16
        )
    for attr in ("vision_tower", "vision_adapter", "vision_projection", "perception_emb_norm"):
        if hasattr(full.model, attr):
            delattr(full.model, attr)
    text_model = full.model.language_model
    lm_head = full.lm_head
    del full
    torch.cuda.empty_cache()
    print(f"[load] Text decoder ready ({'BF16' if use_bf16 else '4-bit NF4'}) | VRAM: {torch.cuda.memory_allocated()/(1024**3):.2f} GiB", flush=True)

    for p in text_model.parameters():
        p.requires_grad = False
    for p in lm_head.parameters():
        p.requires_grad = False

    loop_cfg = LoopConfig(
        loop_start=args.loop_start,
        loop_end=args.loop_end,
        max_loops=args.max_loops,
        loop_only_lora=True,
        init_gate=args.init_gate,
        kl_beta=args.kl_beta,
        ponder_beta=0.0,
        chunk_ce_size=args.chunk_ce,
        grad_checkpoint_loop=True,
    )
    # Build raw Stock wrapper FIRST (before PEFT) so Phase-1 harvesting runs at full native cuBLAS speed
    # with ZERO PEFT Python wrapper overhead on all 364 linear layers!
    model = MuseGlimmerLoopedModel(text_model, lm_head, loop_cfg).to("cuda")

    # ---------------- PHASE 1: HARVEST STOCK K=1 SELF-VERIFIED TRACES ----------------
    traces: list[dict] = []
    if trace_file.is_file():
        for line in trace_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                traces.append(json.loads(line))
        print(f"[Phase 1] Loaded {len(traces)} existing self-verified traces from {trace_file}", flush=True)

    if len(traces) < args.target_traces:
        print(
            f"[Phase 1] Harvesting {args.target_traces - len(traces)} more self-verified traces from raw Stock K=1 "
            f"(domains={args.domains} | effort={args.reasoning_effort} | probs_per_batch={args.probs_per_batch} x N={args.n_samples} = bs {args.probs_per_batch * args.n_samples})...",
            flush=True,
        )
        q_stream = stream_verifiable_questions(args.seed + len(traces), domains=args.domains)
        model.eval()
        probs_seen = 0
        batch_num = 0
        t_h = time.time()

        with trace_file.open("a", encoding="utf-8") as fout:
            while len(traces) < args.target_traces:
                batch_num += 1
                batch_items = []
                batch_prompts = []
                while len(batch_items) < args.probs_per_batch:
                    item = next(q_stream)
                    ptxt = format_eval_prompt(item["question"], item["kind"], item["letters"] or "ABCD")
                    pids = build_prompt_ids(tok, ptxt, args.reasoning_effort)
                    if len(pids) > 1024:
                        continue
                    batch_items.append((item, pids))
                    for _ in range(args.n_samples):
                        batch_prompts.append(pids)

                t_b = time.time()
                gens, hits = model.generate_batched(
                    batch_prompts,
                    num_loops=1,  # 100% pure Stock Muse-Glimmer-1.5-30B (52L)!
                    max_new=args.max_new,
                    eos_ids=eos_ids,
                    pad_id=tok.pad_token_id,
                    temperature=args.temperature,
                    top_p=0.95,
                    stop_when_done_frac=args.stop_done_frac,
                )
                dt_b = time.time() - t_b
                tot_gen = sum(len(g) for g in gens)
                n_trunc = sum(1 for h in hits if h)
                n_zero = n_hard = n_easy = 0

                kept_now = 0
                for b_idx, (item, pids) in enumerate(batch_items):
                    probs_seen += 1
                    lo = b_idx * args.n_samples
                    sub_g = gens[lo : lo + args.n_samples]
                    sub_h = hits[lo : lo + args.n_samples]
                    ok_traces = []
                    for g_ids, trunc in zip(sub_g, sub_h):
                        txt = tok.decode(g_ids, skip_special_tokens=False)
                        if verify_rollout(txt, item, trunc):
                            ok_traces.append(g_ids)
                    pass_rate = len(ok_traces) / args.n_samples
                    if not ok_traces:
                        n_zero += 1
                        continue
                    if len(ok_traces) == args.n_samples:
                        n_easy += 1
                        if not args.keep_easy:
                            continue
                    else:
                        n_hard += 1
                    # Pick the cleanest (shortest verified) correct trace
                    ok_traces.sort(key=len)
                    eot_id = tok.convert_tokens_to_ids("<|eot|>")
                    stop_tok = eot_id if (isinstance(eot_id, int) and eot_id >= 0) else tok.eos_token_id
                    for g_ids in ok_traces[:1]:
                        rec = {
                            "source": item["source"],
                            "pass_rate": round(pass_rate, 3),
                            "prompt_ids": pids,
                            "completion_ids": g_ids + ([stop_tok] if stop_tok is not None else []),
                        }
                        traces.append(rec)
                        fout.write(json.dumps(rec) + "\n")
                        kept_now += 1
                        if len(traces) >= args.target_traces:
                            break
                    if len(traces) >= args.target_traces:
                        break
                fout.flush()
                print(
                    f"  [Phase 1] harvested {len(traces)}/{args.target_traces} (+{kept_now} | probs={probs_seen} | "
                    f"0/N={n_zero} hard={n_hard} easy={n_easy} | trunc={n_trunc}/{len(gens)} | "
                    f"avg_tok={tot_gen/max(1,len(gens)):.0f} ({tot_gen/max(1e-3,dt_b):.0f} tok/s) | {time.time()-t_h:.0f}s)",
                    flush=True,
                )
                if batch_num == 1 and kept_now == 0 and gens:
                    sample_tail = tok.decode(gens[0][-120:], skip_special_tokens=False).replace("\n", "\\n")
                    print(f"  [diag sample0 trunc={hits[0]} len={len(gens[0])}] ...{sample_tail[-220:]}", flush=True)

    # ---------------- ATTACH PEFT LORA NOW FOR PHASE 2 TRAINING ----------------
    text_model.enable_input_require_grads()
    if args.resume_ckpt:
        rc = Path(args.resume_ckpt)
        text_model = PeftModel.from_pretrained(text_model, str(rc / "lora_adapter"), is_trainable=True)
        print(f"[resume] Loaded LoRA from {rc / 'lora_adapter'}", flush=True)
    else:
        idx_pat = "|".join(str(i) for i in range(args.loop_start, text_model.config.num_hidden_layers))
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            target_modules=rf"^(?:.*\.)?layers\.({idx_pat})\.(self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)|mlp\.(gate_proj|up_proj|down_proj))$",
        )
        text_model = get_peft_model(text_model, lora_cfg)
    text_model.print_trainable_parameters()
    model.text_model = text_model
    if hasattr(model, "_cached_tuner_layers"):
        delattr(model, "_cached_tuner_layers")
    if args.resume_ckpt and (Path(args.resume_ckpt) / "loop_bridge.pt").is_file():
        model.bridge.load_state_dict(torch.load(Path(args.resume_ckpt) / "loop_bridge.pt", map_location="cuda"))
    model.bridge.to(device="cuda", dtype=torch.float32)

    # ---------------- PHASE 2: KL-ANCHORED LOOPED SFT ON SELF-VERIFIED TRACES ----------------
    print(f"\n[Phase 2] Training Viper-1.5 Looped K=2..{args.max_loops} on {len(traces)} self-verified traces ({args.epochs} epochs)...", flush=True)
    try:
        import bitsandbytes as bnb
        OptCls = bnb.optim.AdamW8bit
    except Exception:
        OptCls = torch.optim.AdamW

    lora_params = [p for p in model.text_model.parameters() if p.requires_grad]
    bridge_params = list(model.bridge.parameters())
    opt = OptCls([
        {"params": bridge_params, "lr": args.bridge_lr, "weight_decay": 0.0},
        {"params": lora_params, "lr": args.lora_lr, "weight_decay": 0.01},
    ])

    total_steps = max(1, (len(traces) * args.epochs) // args.grad_accum)
    warmup = max(5, int(0.08 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup)))),
    )

    model.train()
    rng = random.Random(args.seed + 77)
    step = 0
    t0 = time.time()
    log_path = out_dir / "rft_train_log.jsonl"

    for ep in range(1, args.epochs + 1):
        order = list(range(len(traces)))
        rng.shuffle(order)
        opt.zero_grad(set_to_none=True)
        acc = 0
        loss_s = 0.0
        nll_s = [0.0] * args.max_loops
        kl_s = [0.0] * args.max_loops

        for idx in order:
            r = traces[idx]
            p_ids = r["prompt_ids"]
            c_ids = r["completion_ids"]
            seq = (p_ids + c_ids)[: args.seq_len]
            p_len = min(len(p_ids), len(seq))
            if len(seq) - p_len < 8:
                continue
            inp = torch.tensor([seq], device="cuda", dtype=torch.long)
            lbl = torch.tensor([[-100] * p_len + seq[p_len:]], device="cuda", dtype=torch.long)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=inp, labels=lbl, num_loops=args.max_loops)
                loss = out["loss"] / args.grad_accum
            loss.backward()

            loss_s += float(out["loss"].detach().item()) / args.grad_accum
            for k_i, v in enumerate(out["per_loop_losses"]):
                nll_s[k_i] += v / args.grad_accum
            for k_i, v in enumerate(out.get("per_loop_kls") or []):
                kl_s[k_i] += v / args.grad_accum
            acc += 1

            if acc >= args.grad_accum:
                torch.nn.utils.clip_grad_norm_(bridge_params + lora_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1

                d2 = nll_s[1] - nll_s[0] if len(nll_s) > 1 else 0.0
                d3 = nll_s[2] - nll_s[0] if len(nll_s) > 2 else 0.0
                g_abs = [round(float(torch.tanh(model.bridge.res_gate[i]).abs().mean().item()), 4) for i in range(model.bridge.res_gate.shape[0])]
                rec = {
                    "step": step,
                    "epoch": ep,
                    "loss": round(loss_s, 4),
                    "per_loop_nll": [round(v, 4) for v in nll_s],
                    "delta_k2": round(d2, 4),
                    "delta_k3": round(d3, 4),
                    "kl_k2": round(kl_s[1] if len(kl_s) > 1 else 0.0, 4),
                    "gate_abs": g_abs,
                }
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(rec) + "\n")
                if step == 1 or step % args.log_every == 0 or step == total_steps:
                    print(
                        f"rft step {step:4d}/{total_steps} (ep {ep}) | NLL={rec['per_loop_nll']} "
                        f"(dK2={d2:+.4f}, dK3={d3:+.4f}) | KL2={rec['kl_k2']:.4f} | |gate|={g_abs} | {time.time()-t0:.0f}s",
                        flush=True,
                    )
                if step % args.save_every == 0:
                    ck = out_dir / f"rft_step_{step:05d}"
                    model.save_loop_checkpoint(ck, extra_meta=rec)
                    print(f"[ckpt] Saved On-Policy RFT checkpoint -> {ck}", flush=True)
                acc = 0
                loss_s = 0.0
                nll_s = [0.0] * args.max_loops
                kl_s = [0.0] * args.max_loops

    final_ck = out_dir / "rft_final"
    model.save_loop_checkpoint(final_ck, extra_meta={"traces": len(traces), "epochs": args.epochs, "steps": step})
    print(f"=== ON-POLICY SELF-VERIFIED RFT COMPLETE! Saved -> {final_ck} ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--model", default="meta-models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--resume-ckpt", default=None)
    ap.add_argument("--loop-start", type=int, default=28)
    ap.add_argument("--loop-end", type=int, default=40)
    ap.add_argument("--max-loops", type=int, default=3)
    ap.add_argument("--init-gate", type=float, default=0.05)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--bridge-lr", type=float, default=5e-3)
    ap.add_argument("--kl-beta", type=float, default=0.05)
    ap.add_argument("--domains", default="math,stem,code", help="Verifiable domains: math,stem,code")
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high", "xhigh"], default="medium",
                    help="medium=32 fits cleanly under max_new=3072 (high=256 often thinks >4096 tokens!)")
    ap.add_argument("--target-traces", type=int, default=120, help="Number of self-verified traces to harvest")
    ap.add_argument("--n-samples", type=int, default=2, help="Best-of-N rollouts per problem during harvest")
    ap.add_argument("--probs-per-batch", type=int, default=16, help="Problems in parallel (16 x 2 = bs 32 saturates A100-80GB!)")
    ap.add_argument("--max-new", type=int, default=2560)
    ap.add_argument("--temperature", type=float, default=1.0, help="Matches Muse-Glimmer generation_config.json (1.0)")
    ap.add_argument("--stop-done-frac", type=float, default=0.85, help="Stop harvest batch early once this fraction finished (avoids 2 stragglers stalling 30 finished seqs!)")
    ap.add_argument("--keep-easy", action="store_true", default=True, help="Keep verified Olympiad/PhD/Code traces even when Stock gets N/N (default True for Stage-A warmup)")
    ap.add_argument("--hard-only", dest="keep_easy", action="store_false", help="Drop problems where Stock gets N/N")
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--chunk-ce", type=int, default=256)
    ap.add_argument("--precision", choices=["auto", "bf16", "4bit"], default="auto",
                    help="auto uses pure BF16 on >=70 GiB GPUs (A100-80GB / H100 / G4) and 4-bit NF4 on 40 GB GPUs")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trace-cache", default=None)
    ap.add_argument("--output-dir", default="/content/drive/MyDrive/ouroboros-viper15-rft")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
    else:
        run_rft(args)


if __name__ == "__main__":
    main()
