"""Ouroboros Viper-1.5 Stage-B GRPO Verifiable-Reward RL Trainer (Zero Extra Reference VRAM!).

Trains the looped Muse-Glimmer-1.5-30B K=2 (64L) reasoning passes directly on verifiable 2026
frontier math problems (`nvidia/Nemotron-RL-math-OpenMathReasoning` + `allenai/Dolci-Think-RL-32B`):
  - Zero extra reference-model VRAM: in Viper-1 (`loop_only_lora=True`), K=1 with LoRA disabled IS
    the exact frozen Stock Meta Muse-Glimmer-1.5-30B (52L) reference policy in the exact same weights!
  - Batched G-rollout generation (`G=4` per problem in 1 left-padded `generate_batched` pass).
  - Exact verifiable boxed-answer + clean-channel format rewards, automatically skipping all-right
    and all-wrong zero-variance groups so 100% of gradient targets hard frontier boundary problems!
  - Chunked softcapped token log-probs + Schulman unbiased KL penalty against Stock K=1 (never
    materializes [B, T, 202048] logits -> fits comfortably on A100-40GB / 80GB / G4-96GB!).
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
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from code_verifier import verify_code_item
from eval_viper_suite import (
    build_prompt_ids,
    extract_last_boxed,
    extract_math_pred,
    extract_user_channel,
    format_eval_prompt,
    math_answers_equal,
)
from looped_muse import LoopConfig, MuseGlimmerLoopedModel


def chunked_token_logprobs(
    hidden_states: torch.Tensor,   # [1, L, H]
    input_ids: torch.LongTensor,   # [1, L]
    prompt_len: int,
    lm_head: torch.nn.Module,
    output_multiplier: float,
    softcap: float,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Compute exact per-token log p(y_t | y_<t) on completion tokens [prompt_len..L-1] in chunks."""
    # Predict token t from hidden state t-1
    start_h = max(0, prompt_len - 1)
    h_comp = hidden_states[0, start_h:-1, :].contiguous()   # [C, H]
    y_comp = input_ids[0, start_h + 1 :].contiguous()       # [C]
    C = y_comp.shape[0]
    if C == 0:
        return hidden_states.new_zeros((0,), dtype=torch.float32)

    def _chunk_lp(hc: torch.Tensor, yc: torch.Tensor) -> torch.Tensor:
        logits = lm_head(hc).float()
        if output_multiplier is not None and output_multiplier != 1.0:
            logits = logits * float(output_multiplier)
        if softcap is not None and softcap > 0.0:
            logits = float(softcap) * torch.tanh(logits / float(softcap))
        log_p = F.log_softmax(logits, dim=-1)
        return log_p.gather(-1, yc.unsqueeze(-1)).squeeze(-1)

    parts = []
    for s in range(0, C, chunk_size):
        e = min(s + chunk_size, C)
        hc = h_comp[s:e]
        yc = y_comp[s:e]
        if hc.requires_grad:
            parts.append(checkpoint(_chunk_lp, hc, yc, use_reentrant=False))
        else:
            parts.append(_chunk_lp(hc, yc))
    return torch.cat(parts, dim=0)  # [C] float32


def score_rollout(text: str, item: dict, hit_max_new: bool) -> float:
    """Exact verifiable reward: boxed math equivalence OR real subprocess unit-test execution!"""
    if item["kind"] == "code":
        ok, frac = verify_code_item(text, item["spec"], stop_on_fail=False)
        if ok:
            return 1.0 if not hit_max_new else 0.9
        if frac > 0.0:
            return round(0.05 + 0.35 * frac, 4)
        return 0.0
    pred = extract_math_pred(text)
    correct = math_answers_equal(pred, item["gt"])
    body = extract_user_channel(text)
    has_boxed = bool(extract_last_boxed(body))
    if correct:
        return 1.0 if (has_boxed and not hit_max_new) else 0.9
    if has_boxed and not hit_max_new:
        return 0.05
    return 0.0


def stream_verifiable_rl_problems(seed: int, domains: str = "math,code"):
    """Stream hard verifiable RL problems (ZERO external teacher solutions — questions + verifiers ONLY!)."""
    from datasets import load_dataset

    want = set(d.strip().lower() for d in domains.split(",") if d.strip())
    streams = []

    if "math" in want:
        for repo, split in (
            ("nvidia/Nemotron-RL-math-OpenMathReasoning", "train"),
            ("allenai/Dolci-Think-RL-32B", "train"),
            ("HuggingFaceH4/MATH-500", "test"),
        ):
            try:
                ds = load_dataset(repo, split=split, streaming=True).shuffle(seed=seed, buffer_size=512)
                it = iter(ds)
                first = next(it)
                streams.append(("math", repo, itertools.chain([first], it)))
                print(f"[rl-data] Connected verifiable MATH stream: {repo} ({split})", flush=True)
                if sum(1 for k, _, _ in streams if k == "math") >= 2:
                    break
            except Exception as e:
                print(f"[rl-data] Skip {repo}: {type(e).__name__}: {str(e)[:100]}", flush=True)

    if "code" in want:
        for repo, split in (
            ("open-r1/verifiable-coding-problems-python_decontaminated", "train"),
            ("PrimeIntellect/verifiable-coding-problems", "train"),
        ):
            try:
                ds = load_dataset(repo, split=split, streaming=True).shuffle(seed=seed + 13, buffer_size=512)
                it = iter(ds)
                first = next(it)
                streams.append(("code", repo, itertools.chain([first], it)))
                print(f"[rl-data] Connected verifiable CODE stream: {repo} ({split})", flush=True)
                break
            except Exception as e:
                print(f"[rl-data] Skip {repo}: {type(e).__name__}: {str(e)[:100]}", flush=True)

    if not streams:
        raise RuntimeError("No verifiable RL dataset stream available!")

    rng = random.Random(seed)
    weights = [0.40 if kind == "code" else 0.30 for kind, _, _ in streams]
    while True:
        kind, repo, it = rng.choices(streams, weights=weights, k=1)[0]
        try:
            row = next(it)
        except StopIteration:
            break
        if kind == "code":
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
            yield {"kind": "code", "question": q, "spec": spec}
        elif "question" in row and row.get("expected_answer"):
            q = str(row["question"]).strip()
            ans = str(row["expected_answer"]).strip()
            if q and ans and len(ans) <= 48:
                yield {"kind": "math", "question": q, "gt": ans}
        elif "prompt" in row and row.get("ground_truth"):
            gt = row["ground_truth"]
            ans = str(gt[0] if isinstance(gt, list) and gt else gt).strip()
            q = str(row["prompt"]).strip()
            if q and ans and len(ans) <= 32 and not ans.startswith("{"):
                yield {"kind": "math", "question": q, "gt": ans}
        elif "problem" in row and row.get("answer"):
            yield {"kind": "math", "question": str(row["problem"]).strip(), "gt": str(row["answer"]).strip()}


def run_local_smoke_test():
    """Verify full GRPO batched rollout -> reward -> advantage -> chunked KL-regularized backward on CPU!"""
    from peft import LoraConfig, get_peft_model
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel

    print("=== RUNNING VIPER-1.5 GRPO SMOKE TEST (CPU) ===")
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
    text_model.enable_input_require_grads()
    text_model = get_peft_model(text_model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "o_proj", "down_proj"]))
    lcfg = LoopConfig(loop_start=4, loop_end=8, max_loops=2, loop_only_lora=True, init_gate=0.1, grad_checkpoint_loop=True)
    model = MuseGlimmerLoopedModel(text_model, lm_head, lcfg)

    prompt = [5, 11, 23, 42, 7]
    model.eval()
    gens, hits = model.generate_batched([prompt] * 4, num_loops=2, max_new=8, eos_ids=(-1,), pad_id=0, temperature=1.0)
    assert len(gens) == 4 and all(len(g) == 8 for g in gens)

    # Synthetic rewards with non-zero variance -> verify GRPO loss + Stock K=1 KL backward flows cleanly!
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.05])
    advs = (rewards - rewards.mean()) / (rewards.std() + 1e-4)

    opt = torch.optim.AdamW(
        list(model.bridge.parameters()) + [p for p in model.text_model.parameters() if p.requires_grad],
        lr=1e-3,
    )
    model.train()
    opt.zero_grad()
    tot_loss = 0.0
    for g_ids, adv in zip(gens, advs.tolist()):
        full_ids = torch.tensor([prompt + g_ids], dtype=torch.long)
        with torch.no_grad():
            h_ref = model.forward_single_loop(full_ids, num_loops=1)
            lp_ref = chunked_token_logprobs(h_ref, full_ids, len(prompt), lm_head, model.output_multiplier, model.softcap, 4)
        h_pol = model.forward_single_loop(full_ids, num_loops=2)
        lp_pol = chunked_token_logprobs(h_pol, full_ids, len(prompt), lm_head, model.output_multiplier, model.softcap, 4)
        log_ratio = (lp_ref - lp_pol).clamp(-10.0, 10.0)
        kl = (torch.exp(log_ratio) - log_ratio - 1.0).mean()
        # On-policy GRPO objective (ratio = 1 at first step, grad through lp_pol!)
        pg = -(adv * lp_pol).mean()
        loss = (pg + 0.04 * kl) / len(gens)
        loss.backward()
        tot_loss += float(loss.item())

    gnorm = model.bridge.res_gate.grad.norm().item()
    opt.step()
    assert gnorm > 0.0, "Zero GRPO gradient on LoopBridge gate!"
    print(f"  [PASS? True] GRPO 4-rollout step loss={tot_loss:.4f} | bridge gate grad_norm={gnorm:.4f}")
    assert score_rollout("assistant to=user<|message|>\\boxed{42}", {"kind": "math", "gt": "42"}, False) == 1.0
    assert score_rollout("assistant to=user<|message|>\\boxed{41}", {"kind": "math", "gt": "42"}, False) == 0.05
    assert score_rollout(
        "assistant to=user<|message|>```python\nprint(int(input())*2)\n```",
        {"kind": "code", "spec": {"mode": "stdin", "cases": [{"input": "7\n", "output": "14\n"}]}},
        False,
    ) == 1.0
    print("=== VIPER-1.5 GRPO SMOKE TEST 100% PASSED! ===")


def train_grpo(args):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer, BitsAndBytesConfig, MuseGlimmerForConditionalGeneration

    if args.from_scratch:
        ckpt = None
        lcfg = LoopConfig(
            loop_start=args.loop_start,
            loop_end=args.loop_end,
            max_loops=max(2, args.train_k),
            loop_only_lora=True,
            init_gate=args.init_gate,
            kl_beta=args.kl_beta,
            ponder_beta=0.0,
            chunk_ce_size=args.chunk_ce,
            grad_checkpoint_loop=True,
        )
    else:
        ckpt = Path(args.init_ckpt)
        meta = json.loads((ckpt / "loop_config.json").read_text(encoding="utf-8"))
        valid_fields = set(LoopConfig.__dataclass_fields__.keys())
        lcfg = LoopConfig(**{k: v for k, v in meta["loop_config"].items() if k in valid_fields})
        lcfg.grad_checkpoint_loop = True

    print(
        f"=== OUROBOROS VIPER-1.5 {'ZERO-TEACHER LOOP-GRPO (FROM SCRATCH)' if args.from_scratch else 'STAGE-B GRPO RL'} ===\n"
        f"Init ckpt: {ckpt or 'STOCK K=1 (ZERO-TEACHER!)'} | K_train={args.train_k} (vs Frozen Stock K=1 ref!) | G={args.group_size} | "
        f"max_new={args.max_new} | kl_beta={args.kl_beta} | lr={args.lr}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eos_ids = tuple(set(
        x for x in (tok.eos_token_id, tok.convert_tokens_to_ids("<|eot|>"), 200001, 200008)
        if isinstance(x, int) and x >= 0
    ))

    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    use_bf16 = (args.precision == "bf16") or (args.precision == "auto" and vram_gib >= 70.0)
    if use_bf16:
        print(f"[load] GPU VRAM={vram_gib:.1f} GiB -> Loading PURE UNQUANTIZED BF16 {args.model} (2-3x faster & exact Stock K=1 KL!)", flush=True)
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
    text_model.enable_input_require_grads()

    if args.from_scratch:
        idx_pat = "|".join(str(i) for i in range(lcfg.loop_start, text_model.config.num_hidden_layers))
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            target_modules=rf"^(?:.*\.)?layers\.({idx_pat})\.(self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)|mlp\.(gate_proj|up_proj|down_proj))$",
        )
        text_model = get_peft_model(text_model, lora_cfg)
        model = MuseGlimmerLoopedModel(text_model, lm_head, lcfg).to("cuda")
    else:
        text_model = PeftModel.from_pretrained(text_model, str(ckpt / "lora_adapter"), is_trainable=True)
        model = MuseGlimmerLoopedModel(text_model, lm_head, lcfg).to("cuda")
        model.bridge.load_state_dict(torch.load(ckpt / "loop_bridge.pt", map_location="cuda"))
    model.bridge.to(device="cuda", dtype=torch.float32)

    try:
        import bitsandbytes as bnb
        OptCls = bnb.optim.AdamW8bit
    except Exception:
        OptCls = torch.optim.AdamW

    lora_params = [p for p in model.text_model.parameters() if p.requires_grad]
    bridge_params = list(model.bridge.parameters())
    opt = OptCls([
        {"params": bridge_params, "lr": args.lr * 10.0, "weight_decay": 0.0},
        {"params": lora_params, "lr": args.lr, "weight_decay": 0.01},
    ])

    prob_stream = stream_verifiable_rl_problems(args.seed, domains=args.domains)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "grpo_log.jsonl"

    step = 0
    tried = 0
    skipped_zero_var = 0
    t0 = time.time()

    while step < args.max_steps:
        # 1. Sample `probs_per_batch` problems and generate ALL `probs_per_batch * G` rollouts in ONE parallel pass!
        batch_meta = []
        batch_prompts = []
        while len(batch_meta) < args.probs_per_batch:
            item = next(prob_stream)
            tried += 1
            prompt_txt = format_eval_prompt(item["question"], item["kind"])
            p_ids = build_prompt_ids(tok, prompt_txt, args.reasoning_effort)
            if len(p_ids) > 1024:
                continue
            batch_meta.append((p_ids, item))
            for _ in range(args.group_size):
                batch_prompts.append(p_ids)

        model.eval()
        all_gens, all_hits = model.generate_batched(
            batch_prompts,
            num_loops=args.train_k,
            max_new=args.max_new,
            eos_ids=eos_ids,
            pad_id=tok.pad_token_id,
            temperature=args.temperature,
            top_p=0.95,
        )

        # Keep only non-zero-variance groups from this parallel batch
        active_groups = []
        for bi, (p_ids, item) in enumerate(batch_meta):
            lo = bi * args.group_size
            gens = all_gens[lo : lo + args.group_size]
            hits = all_hits[lo : lo + args.group_size]
            texts = [tok.decode(g, skip_special_tokens=False) for g in gens]
            rewards = [score_rollout(t, item, h) for t, h in zip(texts, hits)]
            r_t = torch.tensor(rewards, dtype=torch.float32)
            if r_t.std().item() < 1e-4:
                skipped_zero_var += 1
                continue
            advs = ((r_t - r_t.mean()) / (r_t.std() + 1e-4)).tolist()
            active_groups.append((p_ids, gens, rewards, r_t, advs))

        if not active_groups:
            print(
                f"[grpo] tried={tried} step={step} skipped_zero_var={skipped_zero_var} "
                f"(batch of {len(batch_meta)} all zero-var, avg_len={sum(len(g) for g in all_gens)/max(1,len(all_gens)):.0f})",
                flush=True,
            )
            continue

        # 2. On-policy GRPO gradient update over all active boundary groups in this batch!
        model.train()
        opt.zero_grad(set_to_none=True)
        kl_acc = 0.0
        pg_acc = 0.0
        valid_g = 0
        denom = float(len(active_groups) * args.group_size)

        for p_ids, gens, rewards, r_t, advs in active_groups:
            for g_ids, adv in zip(gens, advs):
                if not g_ids:
                    continue
                seq = (p_ids + g_ids)[: args.max_train_seq]
                if len(seq) <= len(p_ids) + 4:
                    continue
                full_ids = torch.tensor([seq], device="cuda", dtype=torch.long)

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h_ref = model.forward_single_loop(full_ids, num_loops=1)
                    lp_ref = chunked_token_logprobs(
                        h_ref, full_ids, len(p_ids), lm_head, model.output_multiplier, model.softcap, args.chunk_ce
                    )
                    del h_ref

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h_pol = model.forward_single_loop(full_ids, num_loops=args.train_k)
                    lp_pol = chunked_token_logprobs(
                        h_pol, full_ids, len(p_ids), lm_head, model.output_multiplier, model.softcap, args.chunk_ce
                    )
                    log_ratio = (lp_ref - lp_pol).clamp(-10.0, 10.0)
                    kl = (torch.exp(log_ratio) - log_ratio - 1.0).mean()
                    pg = -(float(adv) * lp_pol).mean()
                    loss = (pg + args.kl_beta * kl) / denom

                loss.backward()
                kl_acc += float(kl.detach().item())
                pg_acc += float(pg.detach().item())
                valid_g += 1
                del full_ids, h_pol, lp_ref, lp_pol, loss

        if valid_g == 0:
            continue

        torch.nn.utils.clip_grad_norm_(bridge_params + lora_params, 1.0)
        opt.step()
        step += 1

        all_active_r = [x for _, _, rs, _, _ in active_groups for x in rs]
        all_active_lens = [len(g) for _, gs, _, _, _ in active_groups for g in gs]
        rec = {
            "step": step,
            "tried": tried,
            "active_probs": len(active_groups),
            "skipped_zero_var": skipped_zero_var,
            "mean_reward": round(sum(all_active_r) / max(1, len(all_active_r)), 3),
            "rewards": [round(x, 2) for x in all_active_r[:8]],
            "avg_gen_tok": round(sum(all_active_lens) / max(1, len(all_active_lens)), 1),
            "kl_vs_stock": round(kl_acc / valid_g, 4),
            "pg_loss": round(pg_acc / valid_g, 4),
            "gate_abs": [round(float(torch.tanh(model.bridge.res_gate[i]).abs().mean().item()), 4) for i in range(model.bridge.res_gate.shape[0])],
            "elapsed_s": round(time.time() - t0, 1),
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        print(
            f"grpo step {step:4d}/{args.max_steps} (tried={tried}, active={len(active_groups)}/{len(batch_meta)}) | "
            f"mean_r={rec['mean_reward']:.2f} | len={rec['avg_gen_tok']:.0f} | KL={rec['kl_vs_stock']:.4f} | "
            f"|gate|={rec['gate_abs']} | {rec['elapsed_s']:.0f}s",
            flush=True,
        )

        if step % args.save_every == 0 or step == args.max_steps:
            ck = out_dir / f"grpo_step_{step:05d}"
            model.save_loop_checkpoint(ck, extra_meta=rec)
            print(f"[ckpt] Saved GRPO checkpoint -> {ck}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--from-scratch", action="store_true", help="Viper-Zero mode: skip SFT entirely and train K=2 straight from Stock K=1!")
    ap.add_argument("--init-ckpt", default=None, help="RFT/SFT Viper checkpoint to warm-start GRPO from")
    ap.add_argument("--model", default="meta-models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--loop-start", type=int, default=28)
    ap.add_argument("--loop-end", type=int, default=40)
    ap.add_argument("--init-gate", type=float, default=0.05)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--train-k", type=int, default=2)
    ap.add_argument("--domains", default="math,code", help="Verifiable RL domains: math,code (or math / code)")
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--probs-per-batch", type=int, default=4,
                    help="Problems generated in parallel per step (batch_size = probs * group_size; 4x4=16 saturates A100-80GB!)")
    ap.add_argument("--max-new", type=int, default=3072)
    ap.add_argument("--max-train-seq", type=int, default=3584)
    ap.add_argument("--precision", choices=["auto", "bf16", "4bit"], default="auto",
                    help="auto uses pure BF16 on >=70 GiB GPUs (A100-80GB / H100 / G4) and 4-bit NF4 on 40 GB GPUs")
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high", "xhigh"], default="medium")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--chunk-ce", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default="/content/drive/MyDrive/ouroboros-viper15-grpo")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
    else:
        if (not args.from_scratch) and (not args.init_ckpt):
            raise ValueError("Pass --init-ckpt or --from-scratch for GRPO training")
        train_grpo(args)


if __name__ == "__main__":
    main()
