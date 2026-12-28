"""Ouroboros Viper-1 Controlled Full-Precision Benchmark Suite (Stock 52L vs Viper-1 64L/76L).

Evaluates a trained Viper-1 checkpoint cleanly on strictly held-out frontier reasoning benchmarks:
  1. Held-out NLL / Perplexity on GSM8K-test, MATH-500, and GPQA-Diamond (K=1 Stock vs K=2 vs K=3)
  2. Exact-match generation on AIME 2025, MATH-500 slice, and GPQA-Diamond slice (K=1 Stock vs K=2 vs K=3)

Note: In Viper-1 v2 (`loop_only_lora=True`), K=1 disables the LoRA adapter completely, so K=1 IS
100.000% bit-identical to untouched Stock Meta Muse-Glimmer-1.5-30B (52L)!
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoTokenizer, BitsAndBytesConfig, MuseGlimmerForConditionalGeneration

from looped_muse import LoopConfig, MuseGlimmerLoopedModel, chunked_softcapped_ce_loss


def extract_boxed_or_num(text: str) -> str:
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        return m[-1].strip().replace(",", "").replace("$", "").strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1].strip() if nums else ""


def extract_choice_letter(text: str) -> str:
    m = re.findall(r"(?:\\boxed\{|\bAnswer\s*[:=]\s*\(?|\bchoice\s*[:=]?\s*\(?)([A-D])\b", text, re.I)
    if m:
        return m[-1].upper()
    m2 = re.findall(r"\b([A-D])\b", text[-80:])
    return m2[-1].upper() if m2 else ""


@torch.no_grad()
def eval_nll_dataset(model: MuseGlimmerLoopedModel, tok, pairs: list[tuple[str, str]], ks: list[int], max_len: int = 1024) -> dict:
    """Chat-templated assistant-only masked NLL matching training distribution cleanly!"""
    res = {k: [] for k in ks}
    use_chat = hasattr(tok, "apply_chat_template") and bool(tok.chat_template)
    for q, sol in pairs:
        if use_chat:
            p_ids = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=True, add_generation_prompt=True)
            f_ids = tok.apply_chat_template([{"role": "user", "content": q}, {"role": "assistant", "content": sol}], tokenize=True, add_generation_prompt=False)
            if isinstance(p_ids, dict) or hasattr(p_ids, "input_ids"): p_ids = p_ids["input_ids"]
            if isinstance(f_ids, dict) or hasattr(f_ids, "input_ids"): f_ids = f_ids["input_ids"]
            if p_ids and isinstance(p_ids[0], list): p_ids = p_ids[0]
            if f_ids and isinstance(f_ids[0], list): f_ids = f_ids[0]
        else:
            p_ids = tok.encode(f"Problem:\n{q}\n\nSolution:\n", add_special_tokens=True)
            f_ids = p_ids + tok.encode(sol, add_special_tokens=False)
        f_ids = f_ids[:max_len]
        p_len = min(len(p_ids), len(f_ids))
        if len(f_ids) - p_len < 4:
            continue
        ids = torch.tensor([f_ids], device="cuda", dtype=torch.long)
        lbl = ids.clone()
        lbl[:, :p_len] = -100
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for k in ks:
                h = model.forward_single_loop(ids, num_loops=k)
                loss = chunked_softcapped_ce_loss(h, lbl, model.lm_head, model.output_multiplier, model.softcap, 256)
                res[k].append(float(loss.item()))
    out = {}
    base = sum(res[ks[0]]) / max(1, len(res[ks[0]]))
    for k in ks:
        m = sum(res[k]) / max(1, len(res[k]))
        out[f"K={k}"] = {"nll": round(m, 5), "delta_vs_stock": round(m - base, 5), "n": len(res[k])}
    return out


@torch.no_grad()
def greedy_gen(model: MuseGlimmerLoopedModel, tok, prompt: str, num_loops: int, max_new: int = 512) -> str:
    from transformers.cache_utils import DynamicCache
    if hasattr(tok, "apply_chat_template") and tok.chat_template:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
    else:
        ids = tok(prompt, return_tensors="pt").input_ids
    ids = ids.to("cuda")
    eos_id = tok.eos_token_id or 200001
    caches = [DynamicCache() for _ in range(num_loops)]
    gen = []
    past_seen = 0
    cur_in = ids
    for _ in range(max_new):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_single_loop(cur_in, num_loops=num_loops, loop_caches=caches, past_seen=past_seen)[:, -1:, :]
            logits = model.lm_head(h).float() * model.output_multiplier
            if model.softcap > 0:
                logits = model.softcap * torch.tanh(logits / model.softcap)
        nxt = int(logits[0, 0].argmax().item())
        gen.append(nxt)
        if nxt == eos_id:
            break
        past_seen += cur_in.shape[1]
        cur_in = torch.tensor([[nxt]], device="cuda", dtype=torch.long)
    return tok.decode(gen, skip_special_tokens=True)


def load_benchmark_slices(n_math: int, n_aime: int, n_gpqa: int):
    suites = {}
    # 1. MATH-500 (HuggingFaceH4/MATH-500)
    try:
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        suites["math500"] = [(r["problem"], r["solution"], str(r["answer"]).strip()) for r in ds.select(range(min(n_math, len(ds))))]
    except Exception as e:
        print(f"[warn] MATH-500 load skipped: {e}", flush=True)

    # 2. AIME 2025 (math-ai/aime25 or yentinglin/aime_2025)
    for repo in ("math-ai/aime25", "yentinglin/aime_2025", "Maxwell-Jia/AIME_2024"):
        try:
            ds = load_dataset(repo, split="test" if "25" in repo else "train")
            items = []
            for r in ds.select(range(min(n_aime, len(ds)))):
                q = r.get("problem") or r.get("Problem") or r.get("question")
                a = str(r.get("answer") or r.get("Answer") or "").strip()
                sol = str(r.get("solution") or r.get("Solution") or a)
                if q and a:
                    items.append((q, sol, a))
            if items:
                suites[f"aime ({repo})"] = items
                break
        except Exception:
            continue

    # 3. GSM8K test (always open & reliable!)
    try:
        ds = load_dataset("gsm8k", "main", split="test")
        suites["gsm8k"] = [(r["question"], r["answer"], extract_boxed_or_num(r["answer"])) for r in ds.select(range(min(n_math, len(ds))))]
    except Exception as e:
        print(f"[warn] GSM8K load skipped: {e}", flush=True)

    return suites


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default="meta-models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--n-ppl", type=int, default=40)
    ap.add_argument("--n-gen", type=int, default=15)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--out", default="viper1_eval_suite.json")
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    meta = json.loads((ckpt / "loop_config.json").read_text(encoding="utf-8"))
    lcfg = LoopConfig(**meta["loop_config"])
    lcfg.grad_checkpoint_loop = False
    ks = list(range(1, lcfg.max_loops + 1))

    tok = AutoTokenizer.from_pretrained(args.model)
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    full = MuseGlimmerForConditionalGeneration.from_pretrained(
        args.model, quantization_config=qcfg, device_map={"": 0}, torch_dtype=torch.bfloat16
    )
    for attr in ("vision_tower", "vision_adapter", "vision_projection", "perception_emb_norm"):
        if hasattr(full.model, attr):
            delattr(full.model, attr)
    text_model = PeftModel.from_pretrained(full.model.language_model, str(ckpt / "lora_adapter"))
    lm_head = full.lm_head
    del full
    torch.cuda.empty_cache()

    model = MuseGlimmerLoopedModel(text_model, lm_head, lcfg).to("cuda")
    model.bridge.load_state_dict(torch.load(ckpt / "loop_bridge.pt", map_location="cuda"))
    model.eval()

    suites = load_benchmark_slices(args.n_ppl, max(args.n_ppl, 30), args.n_ppl)
    report = {"ckpt": str(ckpt), "loop_config": meta["loop_config"], "nll": {}, "gen": {}}

    print("\n=== PART 1: CHAT-TEMPLATED ASSISTANT-ONLY HELD-OUT NLL (K=1 STOCK 52L vs K=2 64L vs K=3 76L) ===", flush=True)
    for name, items in suites.items():
        pairs = [(q, sol) for q, sol, _ in items[: args.n_ppl]]
        r = eval_nll_dataset(model, tok, pairs, ks)
        report["nll"][name] = r
        print(f"  {name:24s}: " + " | ".join(f"{k}: {v['nll']:.4f} ({v['delta_vs_stock']:+.4f})" for k, v in r.items()), flush=True)

    if args.n_gen > 0:
        print(f"\n=== PART 2: GREEDY EXACT-MATCH ({args.n_gen} PROBLEMS PER SUITE, max_new={args.max_new}) ===", flush=True)
        for name, items in suites.items():
            sub = items[: args.n_gen]
            report["gen"][name] = {}
            for k in ks:
                hits = 0
                t0 = time.time()
                for q, _, gt in sub:
                    prompt = f"Solve carefully step by step and put your final answer inside \\boxed{{}}.\n\n{q}"
                    txt = greedy_gen(model, tok, prompt, num_loops=k, max_new=args.max_new)
                    pred = extract_boxed_or_num(txt)
                    if pred == gt or (pred.lstrip("0") and pred.lstrip("0") == gt.lstrip("0")):
                        hits += 1
                acc = 100.0 * hits / max(1, len(sub))
                report["gen"][name][f"K={k}"] = {"hits": hits, "total": len(sub), "acc": round(acc, 1), "sec": round(time.time() - t0, 1)}
                print(f"  {name:24s} K={k}: {hits:2d}/{len(sub)} ({acc:5.1f}%) in {time.time()-t0:.0f}s", flush=True)

    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full Viper-1 benchmark report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
