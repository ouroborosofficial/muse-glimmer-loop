"""Zero-Shot Residual Plateau Probe for Muse-Glimmer-1.5-30B (52 layers).

Computes consecutive-layer cosine similarity and block-jump cosine similarity across all 52 layers
so we can pick the mathematically smoothest 4-aligned [loop_start, loop_end) recurrent block
before launching QLoRA loopification on Colab A100 / G4!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, BitsAndBytesConfig, MuseGlimmerForConditionalGeneration


PROBE_PROMPTS = [
    "Prove that there are infinitely many primes congruent to 3 modulo 4. Show every step carefully.",
    "Write a lock-free ring buffer in C++20 with acquire-release memory ordering and explain why relaxed ordering fails on the head index.",
    "A bakery makes 3 types of pastries. Let x, y, z be integers such that x + 2y + 3z = 47 and 2x - y + z = 12. Maximize x*y + z.",
    "Debug a subtle Python asyncio deadlock where a bounded Queue consumer raises CancelledError inside a finally block.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--out", default="plateau_report.json")
    args = ap.parse_args()

    print(f"Loading 4-bit text decoder of {args.model} for layer plateau probe...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    full = MuseGlimmerForConditionalGeneration.from_pretrained(
        args.model,
        quantization_config=qcfg,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    # Free vision stack immediately
    for attr in ("vision_tower", "vision_adapter", "vision_projection", "perception_emb_norm"):
        if hasattr(full.model, attr):
            delattr(full.model, attr)
    torch.cuda.empty_cache()

    text_model = full.model.language_model
    text_model.eval()
    n_layers = text_model.config.num_hidden_layers

    layer_outs: list[list[torch.Tensor]] = [[] for _ in range(n_layers + 1)]

    with torch.no_grad():
        for prompt in PROBE_PROMPTS:
            ids = tok(prompt, return_tensors="pt").input_ids.to(next(text_model.parameters()).device)
            out = text_model(input_ids=ids, output_hidden_states=True, use_cache=False)
            for idx, hs in enumerate(out.hidden_states):
                # Mean pool token vectors in FP32
                layer_outs[idx].append(hs[0].float().cpu())

    cat_states = [torch.cat(chunks, dim=0) for chunks in layer_outs]  # [N_tok, H]

    adj_cos = []
    for i in range(n_layers):
        c = F.cosine_similarity(cat_states[i], cat_states[i + 1], dim=-1).mean().item()
        adj_cos.append(round(c, 5))

    # Score candidate 4-aligned 12-layer and 16-layer loop blocks by:
    #   (a) loop re-entry alignment cos(h_end, h_start)  [higher = smoother recurrence!]
    #   (b) mean internal adjacent cosine similarity
    candidates = []
    for span in (12, 16):
        for s in range(8, n_layers - span - 8 + 1, 4):
            e = s + span
            reentry_cos = F.cosine_similarity(cat_states[e], cat_states[s], dim=-1).mean().item()
            inner_cos = sum(adj_cos[s:e]) / span
            candidates.append({
                "loop_start": s,
                "loop_end": e,
                "span": span,
                "reentry_cos": round(reentry_cos, 5),
                "inner_adj_cos": round(inner_cos, 5),
            })

    candidates.sort(key=lambda x: x["reentry_cos"], reverse=True)
    report = {
        "model": args.model,
        "num_layers": n_layers,
        "adjacent_cos": adj_cos,
        "top_loop_blocks": candidates[:10],
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== TOP 6 4-ALIGNED LOOP BLOCKS (HIGHEST RE-ENTRY COSINE) ===")
    for c in candidates[:6]:
        print(f"  layers [{c['loop_start']:2d}..{c['loop_end']:2d}) span={c['span']:2d} | reentry_cos={c['reentry_cos']:.5f} | inner_adj={c['inner_adj_cos']:.5f}")
    print(f"Saved full report -> {args.out}")


if __name__ == "__main__":
    main()
