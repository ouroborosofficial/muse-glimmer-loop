# Ouroboros Looped Muse-Glimmer-1.5-30B (Gated Mid-Block Recurrence)

Retrofits **Meta Muse-Glimmer-1.5-30B** (52 text layers = `13 × [sliding, sliding, sliding, full-NoPE]`, `hidden=6656`, `vocab=202,048`) into a **latent-recurrent ("looped") transformer** with **zero extra weight VRAM**:

- **Zero-init channel-wise residual loop gates** (`res_gate = 0` at step 0 → exact `0.000000` KLD delta vs base Muse Glimmer at initialization!)
- **Prelude skip-anchor injection** (`h_anchor` at `loop_start` prevents recurrent manifold collapse across `K=2..3` passes)
- **Adaptive Halting Head** (ACT / Ouro-style pondering: boilerplate exits at `K=1`, hard reasoning runs `K=2..3` for **68–84 effective layers** in the exact same 16 GB VRAM footprint!)
- **Exact chunked softcapped CE loss** (`T * tanh((lm_head(h) * output_multiplier) / T)`, `chunk_size=256`, `8×` lower logits VRAM on `V=202,048`)

## Files

- `looped_muse.py` — `MuseGlimmerLoopedModel`, `LoopBridgeModule`, exact `chunked_softcapped_ce_loss`
- `data_pipeline.py` — Streaming packed assistant-only dataset mixer (`45%` math reasoning, `35%` coding/SWE, `20%` general chat anti-forgetting anchor)
- `probe_plateau.py` — 2-minute zero-shot layer cosine-similarity probe to choose the smoothest 4-aligned `[loop_start, loop_end)` block
- `train_loop.py` — 4-bit NF4 QLoRA + loop-bridge trainer (auto-checkpoints to Drive + Hugging Face `ouroborosofficial`)
- `eval_loop.py` — Controlled `K=1` (52L) vs `K=2` (68L) vs `K=3` (84L) held-out NLL + GSM8K exact-match evaluator
- `Muse_Glimmer_30B_Looped_Colab.ipynb` — 1-click Google Colab A100 / G4 (96 GB Blackwell) notebook

## Local Smoke Verification (CPU, ~3 seconds)

```bash
python train_loop.py --smoke-test
```

Verified:
- Step-0 exact identity (`max|h1 - h2| = 0.00e+00`, `max|h1 - h3| = 0.00e+00`)
- Chunked softcapped CE parity (`err = 9.54e-07` vs full dense reference)
- Non-zero gate gradients on Step 1 & strictly monotonic per-loop NLL drop (`K=1 > K=2 > K=3`)
