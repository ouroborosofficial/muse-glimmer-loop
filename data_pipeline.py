"""Streaming high-signal reasoning + code + general anti-forgetting dataset mixer for Muse Glimmer loopification.

Mix ratio (default):
  - 45% Hard Math / Multi-step Reasoning (open-r1/OpenR1-Math-220k, fallback nvidia/OpenMathInstruct-2)
  - 35% Coding & Agentic SWE (open-r1/codeforces-cots, fallback iamtarun/python_code_instructions_18k_alpaca)
  - 20% General Chat Anchor (HuggingFaceH4/ultrachat_200k — prevents catastrophic forgetting)

Packs tokenized examples into fixed `seq_len` blocks with exact assistant-only loss masking
(prompt tokens set to -100) so the recurrent loop learns strictly on reasoning/solution generation!
"""
from __future__ import annotations

import itertools
import random
from typing import Iterator

import torch
from torch.utils.data import IterableDataset


def _extract_pair(row: dict, source: str) -> tuple[str, str] | None:
    """Normalize diverse HF dataset schemas into (user_prompt, assistant_response)."""
    if "messages" in row and isinstance(row["messages"], list) and len(row["messages"]) >= 2:
        msgs = row["messages"]
        user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        asst = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
        if user and asst:
            return str(user), str(asst)

    if "problem" in row:
        q = str(row["problem"])
        # OpenR1-Math / Codeforces-CoTs may hold `generations` list or `solution`
        if isinstance(row.get("generations"), list) and row["generations"]:
            a = str(row["generations"][0])
        else:
            a = str(row.get("solution") or row.get("generation") or row.get("answer") or "")
        if q and a:
            return q, a

    if "instruction" in row and "output" in row:
        inp = f"\n\n{row['input']}" if row.get("input") else ""
        return f"{row['instruction']}{inp}", str(row["output"])

    if "prompt" in row and ("completion" in row or "response" in row):
        return str(row["prompt"]), str(row.get("completion") or row.get("response"))

    return None


def _try_stream(candidates: list[tuple[str, str | None, str]], seed: int):
    from datasets import load_dataset

    last_err = None
    for name, subset, split in candidates:
        try:
            ds = load_dataset(name, subset, split=split, streaming=True)
            ds = ds.shuffle(seed=seed, buffer_size=500)
            it = iter(ds)
            first = next(it)
            print(f"[data] Connected stream: {name} ({subset or 'default'} / {split})", flush=True)
            return name, itertools.chain([first], it)
        except Exception as e:
            last_err = e
            print(f"[data] Fallback past {name}: {type(e).__name__}: {str(e)[:100]}", flush=True)
    raise RuntimeError(f"All dataset candidates failed: {last_err}")


class MixedPackedLoopDataset(IterableDataset):
    """Packs streaming (user, assistant) reasoning/code/chat examples into fixed `seq_len` tensors."""

    def __init__(
        self,
        tokenizer,
        seq_len: int = 2048,
        seed: int = 42,
        max_samples: int = 10000,
        weights: tuple[float, float, float] = (0.45, 0.35, 0.20),
    ):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.seed = seed
        self.max_samples = max_samples
        self.weights = weights

    def _format_and_tokenize(self, user: str, asst: str) -> tuple[list[int], list[int]]:
        tok = self.tokenizer
        if hasattr(tok, "apply_chat_template") and tok.chat_template:
            prompt_ids = tok.apply_chat_template(
                [{"role": "user", "content": user}],
                tokenize=True,
                add_generation_prompt=True,
            )
            full_ids = tok.apply_chat_template(
                [{"role": "user", "content": user}, {"role": "assistant", "content": asst}],
                tokenize=True,
                add_generation_prompt=False,
            )
            # Handle transformers v5 BatchEncoding return type if needed
            if hasattr(prompt_ids, "input_ids"):
                prompt_ids = prompt_ids["input_ids"]
            if hasattr(full_ids, "input_ids"):
                full_ids = full_ids["input_ids"]
            if prompt_ids and isinstance(prompt_ids[0], list):
                prompt_ids = prompt_ids[0]
            if full_ids and isinstance(full_ids[0], list):
                full_ids = full_ids[0]
        else:
            prompt_ids = tok.encode(f"User:\n{user}\n\nAssistant:\n", add_special_tokens=True)
            full_ids = prompt_ids + tok.encode(asst, add_special_tokens=False) + [tok.eos_token_id or 2]

        labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids):]
        if len(full_ids) > self.seq_len:
            full_ids = full_ids[: self.seq_len]
            labels = labels[: self.seq_len]
        return full_ids, labels

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        rng = random.Random(self.seed)

        math_name, math_it = _try_stream([
            ("open-r1/OpenR1-Math-220k", "default", "train"),
            ("nvidia/OpenMathInstruct-2", None, "train_1M"),
            ("gsm8k", "main", "train"),
        ], seed=self.seed)

        code_name, code_it = _try_stream([
            ("open-r1/codeforces-cots", "solutions_py", "train"),
            ("iamtarun/python_code_instructions_18k_alpaca", None, "train"),
            ("sahil2801/CodeAlpaca-20k", None, "train"),
        ], seed=self.seed + 1)

        chat_name, chat_it = _try_stream([
            ("HuggingFaceH4/ultrachat_200k", None, "train_sft"),
            ("Open-Orca/SlimOrca", None, "train"),
        ], seed=self.seed + 2)

        streams = [(math_name, math_it), (code_name, code_it), (chat_name, chat_it)]
        buf_ids: list[int] = []
        buf_lbl: list[int] = []
        emitted = 0

        while emitted < self.max_samples:
            idx = rng.choices([0, 1, 2], weights=self.weights, k=1)[0]
            sname, sit = streams[idx]
            try:
                row = next(sit)
            except StopIteration:
                break
            pair = _extract_pair(row, sname)
            if not pair:
                continue
            ids, lbl = self._format_and_tokenize(pair[0], pair[1])
            if len(ids) < 32 or all(x == -100 for x in lbl):
                continue

            buf_ids.extend(ids)
            buf_lbl.extend(lbl)

            while len(buf_ids) >= self.seq_len and emitted < self.max_samples:
                chunk_ids = buf_ids[: self.seq_len]
                chunk_lbl = buf_lbl[: self.seq_len]
                buf_ids = buf_ids[self.seq_len :]
                buf_lbl = buf_lbl[self.seq_len :]
                if all(x == -100 for x in chunk_lbl):
                    continue
                emitted += 1
                yield {
                    "input_ids": torch.tensor(chunk_ids, dtype=torch.long),
                    "labels": torch.tensor(chunk_lbl, dtype=torch.long),
                    "attention_mask": torch.ones(self.seq_len, dtype=torch.long),
                }
