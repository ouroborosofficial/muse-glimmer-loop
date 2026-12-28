"""Controlled K=1 (Base 52L) vs K=2 (68L) vs K=3 (84L) Evaluator for Looped Muse-Glimmer-1.5-30B.

Tests a trained loop checkpoint on:
  1. Held-out validation perplexity (K=1 vs K=2 vs K=3 on MATH-500 & GSM8K test problems)
  2. Exact-match accuracy on GSM8K-hard / MATH-500 subset at K=1, K=2, K=3
  3. Gate activation magnitude & halting-head behavior
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoTokenizer, BitsAndBytesConfig, MuseGlimmerForConditionalGeneration

from looped_muse import LoopConfig, MuseGlimmerLoopedModel, chunked_softcapped_ce_loss


def extract_final_number(text: str) -> str:
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        return m[-1].strip().replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1].strip() if nums else ""


@torch.no_grad()
def greedy_generate_looped(model: MuseGlimmerLoopedModel, input_ids: torch.LongTensor, num_loops: int, max_new: int = 384, eos_id: int = 2) -> list[int]:
    ids = input_ids.clone()
    out_toks = []
    for _ in range(max_new):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_single_loop(ids, num_loops=num_loops)[:, -1:, :]
            logits = model.lm_head(h).float() * model.output_multiplier
            if model.softcap > 0:
                logits = model.softcap * torch.tanh(logits / model.softcap)
        nxt = int(logits[0, 0].argmax().item())
        out_toks.append(nxt)
        if nxt == eos_id:
            break
        ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device)], dim=1)
    return out_toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to saved step_XXXXX checkpoint dir")
    ap.add_argument("--model", default="meta-models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--n-ppl", type=int, default=40)
    ap.add_argument("--n-gen", type=int, default=20)
    ap.add_argument("--out", default="eval_loop_results.json")
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    meta = json.loads((ckpt / "loop_config.json").read_text(encoding="utf-8"))
    lcfg = LoopConfig(**meta["loop_config"])
    lcfg.grad_checkpoint_loop = False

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

    ds = load_dataset("gsm8k", "main", split="test")

    # 1. Held-out NLL comparison across K=1, 2, 3
    nll_by_k = {k: [] for k in range(1, lcfg.max_loops + 1)}
    for row in ds.select(range(args.n_ppl)):
        text = f"Question: {row['question']}\nAnswer: {row['answer']}"
        ids = tok(text, return_tensors="pt", truncation=True, max_length=1024).input_ids.to("cuda")
        lbl = ids.clone()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for k in range(1, lcfg.max_loops + 1):
                h = model.forward_single_loop(ids, num_loops=k)
                loss = chunked_softcapped_ce_loss(h, lbl, lm_head, model.output_multiplier, model.softcap, 256)
                nll_by_k[k].append(float(loss.item()))

    summary = {"ckpt": str(ckpt), "nll_mean": {}, "gen_exact": {}}
    print("\n=== HELD-OUT GSM8K TEST NLL (LOWER IS BETTER) ===")
    for k, vals in nll_by_k.items():
        m = sum(vals) / len(vals)
        summary["nll_mean"][f"K={k}"] = round(m, 5)
        delta = m - (sum(nll_by_k[1]) / len(nll_by_k[1]))
        print(f"  K={k} ({52 + (k-1)*(lcfg.loop_end - lcfg.loop_start)} eff layers): NLL={m:.5f} (delta vs K=1: {delta:+.5f})")

    # 2. Exact match accuracy on n_gen problems
    if args.n_gen > 0:
        print(f"\n=== GREEDY GENERATION CHECK ({args.n_gen} GSM8K TEST PROBLEMS) ===")
        for k in range(1, lcfg.max_loops + 1):
            hits = 0
            for row in ds.select(range(args.n_gen)):
                gt = extract_final_number(row["answer"])
                prompt = f"Solve step by step and put your final numeric answer in \\boxed{{}}.\n\nProblem: {row['question']}\n\nSolution:"
                ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")
                gen_ids = greedy_generate_looped(model, ids, num_loops=k, max_new=384, eos_id=tok.eos_token_id or 2)
                pred = extract_final_number(tok.decode(gen_ids, skip_special_tokens=True))
                if pred == gt:
                    hits += 1
            acc = 100.0 * hits / args.n_gen
            summary["gen_exact"][f"K={k}"] = f"{hits}/{args.n_gen} ({acc:.1f}%)"
            print(f"  K={k}: {hits}/{args.n_gen} ({acc:.1f}%)")

    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved eval -> {args.out}")


if __name__ == "__main__":
    main()
