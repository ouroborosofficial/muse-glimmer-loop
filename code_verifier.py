"""Sandboxed subprocess Python verifier for LiveCodeBench v6, BigCodeBench, and OpenR1 verifiable coding.

Zero external dependencies beyond Python stdlib. Every candidate solution runs in a fresh child
`sys.executable` process with strict per-test timeouts so infinite loops or crashes never stall
Colab evaluation or GRPO RL rollouts.
"""
from __future__ import annotations

import base64
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import zlib
from typing import Any


def extract_user_text(text: str) -> str:
    """Strip Muse-Glimmer `to=self` reasoning channel if present."""
    marker = "assistant to=user"
    if marker in text:
        tail = text.rsplit(marker, 1)[-1]
        if "<|message|>" in tail:
            tail = tail.split("<|message|>", 1)[-1]
        return tail.strip()
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1].strip()
    return text


def extract_python_code(text: str) -> str:
    """Extract the last fenced Python code block from the assistant's final response."""
    body = extract_user_text(text)
    for src in (body, text):
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", src, re.DOTALL | re.IGNORECASE)
        if blocks:
            return blocks[-1].strip()
    return ""


def decode_lcb_tests(raw: Any) -> list[dict]:
    """Decode LiveCodeBench public (JSON str) or private (base64+zlib+pickle+JSON) test cases."""
    if not raw:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            pass
        try:
            blob = zlib.decompress(base64.b64decode(s.encode("utf-8")))
            try:
                inner = pickle.loads(blob)
            except Exception:
                inner = blob.decode("utf-8", errors="ignore")
            if isinstance(inner, str):
                parsed = json.loads(inner)
                return parsed if isinstance(parsed, list) else []
            return inner if isinstance(inner, list) else []
        except Exception:
            return []
    return []


def _norm_out(s: str) -> str:
    lines = [ln.rstrip() for ln in str(s).replace("\r\n", "\n").strip().splitlines()]
    return "\n".join(lines).strip()


def _tokens_match(got: str, exp: str) -> bool:
    g = _norm_out(got)
    e = _norm_out(exp)
    if g == e:
        return True
    gt = g.split()
    et = e.split()
    if len(gt) != len(et):
        return False
    for a, b in zip(gt, et):
        if a == b:
            continue
        try:
            fa, fb = float(a), float(b)
            if abs(fa - fb) <= 1e-5 * max(1.0, abs(fb)):
                continue
        except ValueError:
            pass
        return False
    return True


def verify_stdin_tests(
    code: str,
    cases: list[dict],
    timeout_s: float = 4.0,
    max_cases: int = 16,
    stop_on_fail: bool = False,
) -> tuple[bool, float]:
    """Execute Python script against stdin/stdout test cases. Returns (all_passed, pass_fraction)."""
    if not code or not cases:
        return False, 0.0
    sub = cases[:max_cases]
    passed = 0
    with tempfile.TemporaryDirectory(prefix="viper_code_") as td:
        script = os.path.join(td, "sol.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(code + "\n")
        for tc in sub:
            inp = str(tc.get("input", ""))
            exp = str(tc.get("output", ""))
            try:
                p = subprocess.run(
                    [sys.executable, "-I", script],
                    input=inp,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    cwd=td,
                )
                ok = (p.returncode == 0) and _tokens_match(p.stdout, exp)
            except Exception:
                ok = False
            if ok:
                passed += 1
            elif stop_on_fail:
                return False, passed / len(sub)
    return (passed == len(sub)), passed / len(sub)


_FUNC_HARNESS = r'''
import ast, json, math, sys, traceback

def _parse_val(s):
    if not isinstance(s, str):
        return s
    t = s.strip()
    for fn in (json.loads, ast.literal_eval):
        try:
            return fn(t)
        except Exception:
            pass
    return t

def _parse_args(raw):
    if isinstance(raw, list):
        return raw
    if not isinstance(raw, str):
        return [raw]
    lines = [ln for ln in raw.replace("\r\n", "\n").splitlines() if ln.strip() != ""]
    if not lines:
        return []
    return [_parse_val(ln) for ln in lines]

def _eq(a, b):
    if a == b:
        return True
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-5 * max(1.0, abs(float(b)))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return all(_eq(x, y) for x, y in zip(a, b))
    return False

spec = json.loads(sys.stdin.read())
code = spec["code"]
fn_name = spec["fn_name"]
cases = spec["cases"]

ns = {}
exec(compile(code, "sol.py", "exec"), ns)

fn = None
if "Solution" in ns and isinstance(ns["Solution"], type):
    inst = ns["Solution"]()
    if hasattr(inst, fn_name):
        fn = getattr(inst, fn_name)
if fn is None and fn_name in ns:
    fn = ns[fn_name]
if fn is None:
    print(json.dumps({"passed": 0, "total": len(cases), "err": f"missing {fn_name}"}))
    sys.exit(0)

passed = 0
for tc in cases:
    try:
        args = _parse_args(tc.get("input", ""))
        exp = _parse_val(tc.get("output", ""))
        got = fn(*args)
        if _eq(got, exp):
            passed += 1
    except Exception:
        pass
print(json.dumps({"passed": passed, "total": len(cases)}))
'''


def verify_functional_tests(
    code: str,
    fn_name: str,
    cases: list[dict],
    timeout_s: float = 8.0,
    max_cases: int = 16,
) -> tuple[bool, float]:
    """Execute functional/LeetCode-style tests via isolated child Python subprocess."""
    if not code or not fn_name or not cases:
        return False, 0.0
    sub = cases[:max_cases]
    payload = json.dumps({"code": code, "fn_name": fn_name, "cases": sub})
    with tempfile.TemporaryDirectory(prefix="viper_fn_") as td:
        try:
            p = subprocess.run(
                [sys.executable, "-I", "-c", _FUNC_HARNESS],
                input=payload,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=td,
            )
            if p.returncode != 0:
                return False, 0.0
            res = json.loads(p.stdout.strip().splitlines()[-1])
            passed = int(res.get("passed", 0))
            total = max(1, int(res.get("total", len(sub))))
            return (passed == total), passed / total
        except Exception:
            return False, 0.0


def verify_unittest_suite(code: str, test_code: str, timeout_s: float = 10.0) -> tuple[bool, float]:
    """Execute a BigCodeBench unittest.TestCase suite against candidate Python code."""
    if not code or not test_code:
        return False, 0.0
    runner = (
        f"{code}\n\n{test_code}\n\n"
        "if __name__ == '__main__':\n"
        "    import unittest\n"
        "    res = unittest.main(exit=False, verbosity=0).result\n"
        "    tot = max(1, res.testsRun)\n"
        "    ok = max(0, tot - len(res.failures) - len(res.errors))\n"
        "    print(f'__VIPER_UT__:{ok}/{tot}')\n"
    )
    with tempfile.TemporaryDirectory(prefix="viper_bcb_") as td:
        script = os.path.join(td, "test_sol.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(runner)
        try:
            p = subprocess.run(
                [sys.executable, script],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=td,
            )
            m = re.search(r"__VIPER_UT__:(\d+)/(\d+)", p.stdout)
            if m:
                ok_n, tot_n = int(m.group(1)), max(1, int(m.group(2)))
                return (ok_n == tot_n), ok_n / tot_n
            return False, 0.0
        except Exception:
            return False, 0.0


def verify_code_item(response_text: str, spec: dict, stop_on_fail: bool = False) -> tuple[bool, float]:
    """Unified verifier for LiveCodeBench, BigCodeBench, and OpenR1 verifiable coding items."""
    code = extract_python_code(response_text)
    if not code:
        return False, 0.0
    mode = spec.get("mode", "stdin")
    if mode == "unittest":
        return verify_unittest_suite(code, spec["test_code"], timeout_s=spec.get("timeout_s", 10.0))
    if mode == "functional":
        return verify_functional_tests(
            code, spec["fn_name"], spec["cases"], timeout_s=spec.get("timeout_s", 8.0), max_cases=spec.get("max_cases", 16)
        )
    return verify_stdin_tests(
        code, spec["cases"], timeout_s=spec.get("timeout_s", 4.0), max_cases=spec.get("max_cases", 16), stop_on_fail=stop_on_fail
    )


if __name__ == "__main__":
    # Fast self-test
    ok1, f1 = verify_code_item(
        "assistant to=user<|message|>```python\na, b = map(int, input().split())\nprint(a + b)\n```",
        {"mode": "stdin", "cases": [{"input": "2 3\n", "output": "5\n"}, {"input": "10 20\n", "output": "30\n"}]},
    )
    ok2, f2 = verify_code_item(
        "```python\nclass Solution:\n    def add(self, a, b):\n        return a + b\n```",
        {"mode": "functional", "fn_name": "add", "cases": [{"input": "2\n3", "output": "5"}]},
    )
    ok3, f3 = verify_code_item(
        "```python\ndef task_func(x):\n    return x * 2\n```",
        {
            "mode": "unittest",
            "test_code": "import unittest\nclass T(unittest.TestCase):\n    def test_a(self): self.assertEqual(task_func(3), 6)\n",
        },
    )
    assert ok1 and f1 == 1.0 and ok2 and f2 == 1.0 and ok3 and f3 == 1.0
    print("code_verifier self-test 100% PASSED!")
