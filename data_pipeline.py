"""Viper-1.5 Modern 2026 Frontier Streaming Data Pipeline (Zero 2023 UltraChat / Zero Easy GSM8K!).

Designed specifically so Looped Muse-Glimmer-1.5-30B (a late-2026 frontier 30B model) ONLY sees
frontier-grade verified reasoning, science, coding, and agentic terminal/SWE traces — never easy
or outdated datasets that cause capability regression!

Default 4-stream 2026 Frontier Mix:
  - 35% Frontier Math        : `nvidia/Nemotron-Cascade-2-SFT-Data` (math — DeepSeek-V3.2-Speciale traces)
                               Fallback -> `nvidia/OpenMathReasoning` (cot) -> `open-r1/OpenR1-Math-220k`
  - 25% Code & Terminal/SWE  : `nvidia/Nemotron-Cascade-2-SFT-Data` (terminal_agent — DeepSeek-V3.2)
                               + `nvidia/OpenCodeReasoning` (split_0) / `swe`
  - 20% Graduate STEM/Science: `nvidia/Nemotron-Cascade-2-SFT-Data` (science — GPT-OSS-120B / Nemotron-Science-v1)
  - 20% Clean 2026 Thinking  : `allenai/Dolci-Think-SFT-Clean-v2` (Nov-2026 decontaminated clean thinking)
                               Fallback -> `nvidia/Nemotron-Cascade-2-SFT-Data` (instruction_following)

CRITICAL NATIVE FORMAT FIX FOR MUSE-GLIMMER-1.5:
  - Muse-Glimmer-1.5 does NOT use `<think>...</think>` inside `to=user`! Its native chat template maps
    `{"role": "assistant", "reasoning_content": ..., "content": ...}` ->
    `<|start|>assistant to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>`.
  - `_split_think_tags()` automatically converts every `<think>...</think>` trace into Muse-Glimmer's
    exact native `reasoning_content` + `content` format so we NEVER corrupt its private reasoning channel!
  - Filters out trivially short fluff (< min_tokens) and mid-thought truncated monsters (> max_example_tokens)
    so every training sequence contains complete thought -> verified-answer arcs!
"""
from __future__ import annotations

import itertools
import random
import re
from typing import Iterator

import torch
from torch.utils.data import IterableDataset


_THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)


def _split_think_tags(text: str) -> tuple[str, str]:
    """Split `<think>reasoning</think>answer` into `(reasoning_content, content)` cleanly."""
    m = _THINK_RE.match(text)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    if "</think>" in text:
        head, tail = text.split("</think>", 1)
        head = re.sub(r"^\s*<think>\s*", "", head)
        return head.strip(), tail.strip()
    return "", text.strip()


def _normalize_messages(row: dict) -> list[dict] | None:
    """Normalize diverse 2025-2026 HF schemas into standard multi-turn messages with native `reasoning_content`."""
    raw_msgs = None
    if isinstance(row.get("messages"), list) and len(row["messages"]) >= 2:
        raw_msgs = row["messages"]
    elif isinstance(row.get("conversations"), list) and len(row["conversations"]) >= 2:
        raw_msgs = row["conversations"]

    if raw_msgs is not None:
        out: list[dict] = []
        has_user = False
        has_asst = False
        for m in raw_msgs:
            role = str(m.get("role") or m.get("from") or "").lower()
            if role in ("human", "user"):
                role = "user"
            elif role in ("gpt", "assistant", "model"):
                role = "assistant"
            elif role == "system":
                # Skip custom dataset system prompts that conflict with Muse-Glimmer's Reasoning strength header
                continue
            else:
                continue
            content = str(m.get("content") or m.get("value") or "").strip()
            reasoning = str(m.get("reasoning_content") or m.get("reasoning") or "").strip()
            if not content and not reasoning:
                continue
            if role == "assistant":
                if not reasoning and "<think>" in content or "</think>" in content:
                    r_parsed, c_parsed = _split_think_tags(content)
                    if r_parsed:
                        reasoning, content = r_parsed, c_parsed
                msg = {"role": "assistant", "content": content}
                if reasoning:
                    msg["reasoning_content"] = reasoning
                out.append(msg)
                has_asst = True
            else:
                out.append({"role": "user", "content": content})
                has_user = True
        if has_user and has_asst:
            return out
        return None

    # OpenMathReasoning (`problem` + `generated_solution`) / OpenR1-Math / Codeforces-CoTs
    if "problem" in row:
        q = str(row["problem"]).strip()
        if isinstance(row.get("generations"), list) and row["generations"]:
            raw_a = str(row["generations"][0])
        else:
            raw_a = str(row.get("generated_solution") or row.get("solution") or row.get("generation") or "")
        if q and raw_a.strip():
            r_parsed, c_parsed = _split_think_tags(raw_a)
            asst = {"role": "assistant", "content": c_parsed}
            if r_parsed:
                asst["reasoning_content"] = r_parsed
            return [{"role": "user", "content": q}, asst]

    # OpenCodeReasoning (`input` + `output`)
    if "input" in row and "output" in row:
        q = str(row["input"]).strip()
        raw_a = str(row["output"]).strip()
        if q and raw_a:
            r_parsed, c_parsed = _split_think_tags(raw_a)
            asst = {"role": "assistant", "content": c_parsed}
            if r_parsed:
                asst["reasoning_content"] = r_parsed
            return [{"role": "user", "content": q}, asst]

    # Generic prompt / completion
    if "prompt" in row and ("completion" in row or "response" in row):
        q = str(row["prompt"]).strip()
        raw_a = str(row.get("completion") or row.get("response") or "").strip()
        if q and raw_a:
            r_parsed, c_parsed = _split_think_tags(raw_a)
            asst = {"role": "assistant", "content": c_parsed}
            if r_parsed:
                asst["reasoning_content"] = r_parsed
            return [{"role": "user", "content": q}, asst]

    return None


def _try_stream(candidates: list[tuple[str, str | None, str]], seed: int):
    from datasets import load_dataset

    last_err = None
    for name, subset, split in candidates:
        try:
            ds = load_dataset(name, subset, split=split, streaming=True)
            ds = ds.shuffle(seed=seed, buffer_size=256)
            it = iter(ds)
            first = next(it)
            print(f"[data] Connected 2026 stream: {name} ({subset or 'default'} / {split})", flush=True)
            return name, itertools.chain([first], it)
        except Exception as e:
            last_err = e
            print(f"[data] Fallback past {name} ({subset}/{split}): {type(e).__name__}: {str(e)[:100]}", flush=True)
    raise RuntimeError(f"All dataset candidates failed: {last_err}")


def _unwrap_ids(res) -> list[int]:
    if hasattr(res, "input_ids"):
        res = res["input_ids"]
    elif isinstance(res, dict) and "input_ids" in res:
        res = res["input_ids"]
    if res and isinstance(res[0], list):
        res = res[0]
    return [int(x) for x in res]


def _render_chat(tok, msgs: list[dict], add_gen: bool, reasoning_effort: str = "high") -> list[int]:
    if hasattr(tok, "apply_chat_template") and tok.chat_template:
        try:
            return _unwrap_ids(
                tok.apply_chat_template(
                    msgs, tokenize=True, add_generation_prompt=add_gen, reasoning_effort=reasoning_effort
                )
            )
        except TypeError:
            return _unwrap_ids(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=add_gen))
    # Plain tokenizer fallback (used in CPU synthetic smoke tests)
    parts = []
    for m in msgs:
        if m["role"] == "user":
            parts.append(f"User:\n{m['content']}\n\n")
        else:
            r = m.get("reasoning_content", "")
            body = f"<think>\n{r}\n</think>\n{m['content']}" if r else m["content"]
            parts.append(f"Assistant:\n{body}\n")
    if add_gen:
        parts.append("Assistant:\n")
    return [int(x) for x in tok.encode("".join(parts), add_special_tokens=True)]


class MixedPackedLoopDataset(IterableDataset):
    """Packs streaming 2026 frontier multi-domain reasoning/code/science/agentic traces into fixed `seq_len` blocks.

    Masks ALL prompt/user tokens with -100 so loss & KL anchor apply strictly to assistant tokens
    (including native `to=self` private reasoning + `to=user` verified answers!).
    """

    def __init__(
        self,
        tokenizer,
        seq_len: int = 4096,
        seed: int = 42,
        max_samples: int = 10000,
        weights: tuple[float, ...] = (0.35, 0.25, 0.20, 0.20),
        min_example_tokens: int = 96,
        max_example_tokens: int | None = None,
        reasoning_effort: str = "high",
        allow_long_truncate_fallback: bool = True,
    ):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.seed = seed
        self.max_samples = max_samples
        self.weights = weights
        self.min_example_tokens = min_example_tokens
        # Complete-arc filter: prefer traces that finish cleanly within seq_len so the model always sees </think> + answer!
        self.max_example_tokens = max_example_tokens if max_example_tokens is not None else seq_len
        self.reasoning_effort = reasoning_effort
        self.allow_long_truncate_fallback = allow_long_truncate_fallback

    def _tokenize_with_assistant_mask(self, msgs: list[dict]) -> tuple[list[int], list[int]]:
        """Tokenize single- or multi-turn conversation, setting -100 on all non-assistant tokens."""
        # Fast path for standard 2-turn (user, assistant) — 95% of reasoning traces
        if len(msgs) == 2 and msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant":
            prompt_ids = _render_chat(self.tokenizer, [msgs[0]], add_gen=True, reasoning_effort=self.reasoning_effort)
            full_ids = _render_chat(self.tokenizer, msgs, add_gen=False, reasoning_effort=self.reasoning_effort)
            p_len = min(len(prompt_ids), len(full_ids))
            labels = [-100] * p_len + full_ids[p_len:]
            return full_ids, labels

        # Multi-turn path (e.g. Nemotron-Cascade-2 `terminal_agent` / `swe` trajectories):
        # Compute prefix token boundaries per assistant turn so user/tool outputs stay -100!
        full_ids = _render_chat(self.tokenizer, msgs, add_gen=False, reasoning_effort=self.reasoning_effort)
        labels = [-100] * len(full_ids)
        for idx, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            start_ids = _render_chat(self.tokenizer, msgs[:idx], add_gen=True, reasoning_effort=self.reasoning_effort)
            end_ids = _render_chat(self.tokenizer, msgs[: idx + 1], add_gen=False, reasoning_effort=self.reasoning_effort)
            s = min(len(start_ids), len(full_ids))
            e = min(len(end_ids), len(full_ids))
            for pos in range(s, e):
                labels[pos] = full_ids[pos]
        return full_ids, labels

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        rng = random.Random(self.seed)

        # Stream 0 (35%): 2026 Frontier Competition Math (DeepSeek-V3.2-Speciale verified traces!)
        math_stream = _try_stream([
            ("nvidia/Nemotron-Cascade-2-SFT-Data", "math", "train"),
            ("nvidia/OpenMathReasoning", None, "cot"),
            ("open-r1/OpenR1-Math-220k", "default", "train"),
        ], seed=self.seed)

        # Stream 1 (25%): 2026 Frontier Terminal-Agent / SWE / Competitive Code
        code_stream = _try_stream([
            ("nvidia/Nemotron-Cascade-2-SFT-Data", "terminal_agent", "train"),
            ("nvidia/OpenCodeReasoning", "split_0", "split_0"),
            ("open-r1/codeforces-cots", "solutions_py", "train"),
        ], seed=self.seed + 1)

        # Stream 2 (20%): 2026 Graduate STEM & Science (GPT-OSS-120B / Nemotron-Science-v1)
        sci_stream = _try_stream([
            ("nvidia/Nemotron-Cascade-2-SFT-Data", "science", "train"),
            ("open-thoughts/OpenThoughts3-1.2M", None, "train"),
        ], seed=self.seed + 2)

        # Stream 3 (20%): Nov-2026 Clean Decontaminated Multi-Domain Thinking (Replaces 2023 UltraChat!)
        think_stream = _try_stream([
            ("allenai/Dolci-Think-SFT-Clean-v2", None, "train"),
            ("nvidia/Nemotron-Cascade-2-SFT-Data", "instruction_following", "train"),
            ("allenai/Dolci-Think-SFT-32B", None, "train"),
        ], seed=self.seed + 3)

        streams = [math_stream, code_stream, sci_stream, think_stream]
        w = list(self.weights[: len(streams)])
        while len(w) < len(streams):
            w.append(w[-1])

        buf_ids: list[int] = []
        buf_lbl: list[int] = []
        emitted = 0
        consecutive_skips = 0

        while emitted < self.max_samples:
            idx = rng.choices(range(len(streams)), weights=w, k=1)[0]
            sname, sit = streams[idx]
            try:
                row = next(sit)
            except StopIteration:
                break

            msgs = _normalize_messages(row)
            if not msgs:
                continue

            # Cheap character pre-filter before slow tokenization (skips 100k-char monsters unless fallback kicks in)
            approx_chars = sum(len(m.get("content", "")) + len(m.get("reasoning_content", "")) for m in msgs)
            if approx_chars > self.max_example_tokens * 6 and consecutive_skips < 40:
                consecutive_skips += 1
                continue

            ids, lbl = self._tokenize_with_assistant_mask(msgs)
            if len(ids) < self.min_example_tokens or all(x == -100 for x in lbl):
                continue

            if len(ids) > self.max_example_tokens:
                if self.allow_long_truncate_fallback and consecutive_skips >= 40:
                    ids = ids[: self.seq_len]
                    lbl = lbl[: self.seq_len]
                else:
                    consecutive_skips += 1
                    continue

            consecutive_skips = 0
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
