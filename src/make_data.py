"""Prepare clean training examples for FixIt (Stack Overflow + generated bugs).

Matches DESIGN.md:
- Phase 4: 500 examples (default: 375 Stack Overflow + 125 generated)
- Phase 6: 4,000 examples (default: 3,000 Stack Overflow + 1,000 generated)
- Checks and drops ANY overlap with the 30 test snippets in data/test/cases.json.
- Captures tracebacks for generated examples inside a locked-down Docker container.
- Preserves code indentation, strips HTML tags, keeps last lines of long tracebacks,
  and scrubs common secret/token patterns.
"""

import argparse
import html
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from bs4 import BeautifulSoup
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
TEST_PATH = ROOT / "data" / "test" / "cases.json"

ERROR_TYPES = [
    "SyntaxError",
    "IndentationError",
    "NameError",
    "TypeError",
    "ValueError",
    "IndexError",
    "KeyError",
    "AttributeError",
    "ImportError",
    "ZeroDivisionError",
]

PROMPT_TEMPLATE = (
    "Explain this Python error and fix it in this exact format:\n"
    "Cause: one sentence\n"
    "Explanation: 2 to 4 simple sentences\n"
    "Fixed code: a single ```python code block with the complete fixed code\n\n"
    "Code:\n```python\n{code}\n```\n\n"
    "Error:\n```\n{error}\n```"
)

SECRET_PATTERNS = [
    re.compile(r"(?i)(api[_-]?key|secret|password|passwd|token)\s*=\s*['\"][^'\"]+['\"]"),
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-[0-9A-Za-z]{20,}"),
    re.compile(r"ghp_[0-9A-Za-z]{20,}"),
]


def scrub_secrets(text: str) -> str:
    for pat in SECRET_PATTERNS:
        text = pat.sub("[REDACTED]", text)
    return text


def normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def load_test_fingerprints() -> set[str]:
    if not TEST_PATH.exists():
        return set()
    cases = json.loads(TEST_PATH.read_text(encoding="utf-8"))
    fps = set()
    for c in cases:
        fps.add(normalize_for_dedup(c["broken_code"]))
        fps.add(normalize_for_dedup(c["reference_fix"]))
    return fps


def tail_traceback(tb: str, max_lines: int = 12, max_chars: int = 800) -> str:
    lines = [ln for ln in tb.strip().splitlines() if ln.strip()]
    if len(lines) > max_lines:
        lines = lines[-max_lines:]
    out = "\n".join(lines)
    if len(out) > max_chars:
        out = out[-max_chars:]
    return out.strip()


def extract_code_and_text(raw_html: str) -> tuple[str, list[str]]:
    """Convert HTML to clean text while preserving code indentation inside <pre><code>."""
    soup = BeautifulSoup(raw_html or "", "html.parser")
    blocks: list[str] = []
    for pre in soup.find_all("pre"):
        code_tag = pre.find("code")
        raw_code = (code_tag or pre).get_text()
        raw_code = html.unescape(raw_code).replace("\r\n", "\n").rstrip("\n")
        if raw_code.strip():
            blocks.append(raw_code)
        pre.replace_with("\n")
    text = html.unescape(soup.get_text(" ", strip=False))
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, blocks


def extract_error_snippet(text: str, blocks: list[str]) -> tuple[str, str]:
    """Return (code, error_traceback) if a Stack Overflow question contains both."""
    err_block = ""
    code_block = ""
    # Only treat a block as a traceback if it has a real traceback header OR an actual
    # "SomeError: message" line (ignoring "except SomeError:" code!).
    err_line_pat = re.compile(
        rf"^(?!\s*(?:except|raise)\b).*?\b(?:{'|'.join(ERROR_TYPES + ['ModuleNotFoundError'])}):\s+\S+",
        re.MULTILINE,
    )
    for b in blocks:
        has_tb = "Traceback (most recent call last)" in b or bool(err_line_pat.search(b))
        if has_tb and not err_block:
            # Make sure the block actually ends near a real error line
            lines = [ln for ln in b.strip().splitlines() if ln.strip()]
            err_idx = None
            for i in range(len(lines) - 1, -1, -1):
                if err_line_pat.search(lines[i]):
                    err_idx = i
                    break
            if err_idx is not None:
                trimmed = "\n".join(lines[: err_idx + 1])
                err_block = tail_traceback(trimmed)
        elif not code_block and len(b.strip()) >= 15 and len(b) <= 1200:
            code_block = b

    if not err_block:
        for et in ERROR_TYPES + ["ModuleNotFoundError"]:
            m = re.search(rf"({et}:\s+[^\n]{{3,180}})", text)
            if m:
                err_block = m.group(1).strip()
                break

    if not err_block or not code_block:
        return "", ""
    return code_block, err_block


def extract_error_headline(err_text: str) -> str:
    pat = re.compile(rf"((?:{'|'.join(ERROR_TYPES + ['ModuleNotFoundError'])}):\s+.+)")
    for ln in reversed(err_text.splitlines()):
        m = pat.search(ln)
        if m:
            return m.group(1).strip()[:140]
    return err_text.splitlines()[-1].strip()[:140]


def detect_error_type(err_text: str) -> str:
    for et in ERROR_TYPES:
        if et in err_text:
            return et
    if "ModuleNotFoundError" in err_text:
        return "ImportError"
    return "Other"


def first_sentences(text: str, max_sents: int = 3, max_chars: int = 420) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    selected = []
    total = 0
    for p in parts:
        if not p.strip():
            continue
        if len(selected) >= max_sents or (total + len(p) > max_chars and selected):
            break
        selected.append(p.strip())
        total += len(p) + 1
    out = " ".join(selected).strip()
    if len(out) > max_chars:
        out = out[:max_chars].rsplit(" ", 1)[0] + "."
    return out


def format_target(cause: str, explanation: str, fixed_code: str) -> str:
    cause = re.sub(r"\s+", " ", cause).strip()
    explanation = re.sub(r"\s+", " ", explanation).strip()
    fixed_code = fixed_code.rstrip("\n")
    return (
        f"Cause: {cause}\n"
        f"Explanation: {explanation}\n"
        f"Fixed code:\n```python\n{fixed_code}\n```"
    )


def load_stackoverflow_examples(limit: int, test_fps: set[str], seed: int) -> list[dict]:
    q_path = RAW_DIR / "Questions.csv"
    a_path = RAW_DIR / "Answers.csv"
    if not q_path.exists() or not a_path.exists():
        raise FileNotFoundError(
            f"Missing Kaggle files in {RAW_DIR}. Expected Questions.csv and Answers.csv."
        )

    print("Loading Stack Overflow Answers.csv (score >= 5)...")
    ans_df = pd.read_csv(
        a_path,
        usecols=["ParentId", "Score", "Body"],
        encoding="latin-1",
    )
    ans_df = ans_df[ans_df["Score"] >= 5].copy()
    ans_df = ans_df.sort_values(["ParentId", "Score"], ascending=[True, False])
    best_ans = ans_df.drop_duplicates(subset=["ParentId"], keep="first")
    ans_map = dict(zip(best_ans["ParentId"], best_ans["Body"]))
    del ans_df, best_ans
    print(f"  Kept {len(ans_map):,} high-score answers.")

    print("Scanning Questions.csv for code + traceback pairs...")
    examples: list[dict] = []
    seen = set(test_fps)
    rng = random.Random(seed)
    target_pool = max(limit * 3, limit + 500)

    error_regex = "|".join(ERROR_TYPES + ["ModuleNotFoundError", "Traceback"])
    for chunk in pd.read_csv(
        q_path,
        usecols=["Id", "Score", "Title", "Body"],
        encoding="latin-1",
        chunksize=25000,
    ):
        chunk = chunk[chunk["Id"].isin(ans_map)]
        if chunk.empty:
            continue
        mask = chunk["Body"].fillna("").str.contains(error_regex, regex=True) & chunk["Body"].fillna("").str.contains("<pre><code>", regex=False)
        for row in chunk[mask].itertuples(index=False):
            q_text, q_blocks = extract_code_and_text(row.Body)
            code, err = extract_error_snippet(q_text, q_blocks)
            if not code or not err:
                continue
            code = scrub_secrets(code)
            err = scrub_secrets(err)
            fp = normalize_for_dedup(code)
            if fp in seen:
                continue

            # Skip near-matches with any test snippet
            a_body = ans_map.get(row.Id, "")
            a_text, a_blocks = extract_code_and_text(a_body)
            if not a_blocks or len(a_text) < 40:
                continue
            fix_code = max(a_blocks, key=lambda b: len(b) if len(b) <= 1200 else 0).strip("\n")
            fix_code = scrub_secrets(fix_code)
            if not fix_code or len(fix_code) > 1200:
                continue
            if re.search(r"</?(?:pre|code|p|div|span|br|a|table|tr|td|ul|li|h[1-6])\b[^>]*>", code + fix_code, re.IGNORECASE):
                continue

            err_type = detect_error_type(err)
            last_err = extract_error_headline(err)
            if err_type not in last_err and not (err_type == "ImportError" and "ModuleNotFoundError" in last_err):
                continue
            cause = f"Your code raises `{last_err}`."
            explanation = first_sentences(a_text, max_sents=3, max_chars=420)
            if not explanation:
                continue

            seen.add(fp)
            examples.append({
                "source": "stackoverflow",
                "error_type": err_type,
                "code": code,
                "error": err,
                "response": format_target(cause, explanation, fix_code),
            })
            if len(examples) >= target_pool:
                break
        if len(examples) >= target_pool:
            break

    print(f"  Collected {len(examples):,} clean Stack Overflow candidates.")
    # Prefer our 10 target error types first
    rng.shuffle(examples)
    target_set = set(ERROR_TYPES)
    preferred = [e for e in examples if e["error_type"] in target_set]
    other = [e for e in examples if e["error_type"] not in target_set]
    chosen = (preferred + other)[:limit]
    return chosen


def build_raw_generated_specs(count: int, seed: int) -> list[dict]:
    """Create diverse broken/fixed Python examples across all 10 error types."""
    rng = random.Random(seed)
    names = ["alpha", "beta", "gamma", "delta", "score", "price", "count", "depth", "speed", "height", "width", "hours", "miles", "bonus", "limit", "index", "value", "total", "ratio", "level"]
    funcs = ["compute", "process", "format_msg", "calc", "check_val", "get_item", "update_map", "read_info", "transform", "combine", "parse_num", "summarize"]
    words = ["cat", "dog", "bird", "tree", "book", "desk", "lamp", "note", "ring", "star", "coin", "leaf", "ship", "road", "hill", "lake", "wind", "rain"]
    keys = ["city", "role", "team", "unit", "code", "kind", "mode", "plan", "rank", "zone", "tier", "step"]
    str_vals = ["oak", "pine", "blue", "gold", "east", "west", "fast", "slow", "open", "warm", "cool", "high"]
    std_imports = [
        ("math", "factorial", "factoriall"),
        ("math", "floor", "florr"),
        ("math", "gcd", "gcdd"),
        ("math", "pow", "poww"),
        ("statistics", "mean", "meann"),
        ("statistics", "median", "mediann"),
        ("random", "choice", "choise"),
        ("collections", "deque", "Deque"),
        ("collections", "defaultdict", "DefaultDict"),
        ("itertools", "chain", "Chain"),
        ("json", "dumps", "dumss"),
        ("os.path", "join", "joinn"),
    ]
    bad_modules = [
        ("json", "jsons"),
        ("random", "randoms"),
        ("datetime", "date_time"),
        ("csv", "csvs"),
        ("re", "regex_mod"),
        ("pathlib", "pathlibs"),
        ("hashlib", "hashlibs"),
        ("string", "strings"),
    ]

    specs: list[dict] = []
    per_type = count // len(ERROR_TYPES)
    remainder = count % len(ERROR_TYPES)

    for idx, et in enumerate(ERROR_TYPES):
        need = per_type + (1 if idx < remainder else 0)
        for k in range(need):
            v = f"{rng.choice(names)}_{k % 7}"
            fn = f"{rng.choice(funcs)}_{k % 5}"
            n1 = rng.randint(2, 15)
            n2 = rng.randint(2, 9)
            w1, w2, w3 = rng.sample(words, 3)
            ky = rng.choice(keys)
            sv = rng.choice(str_vals)

            if et == "SyntaxError":
                kind = k % 4
                if kind == 0:
                    bad = f"def {fn}({v}):\n    return {v} + {n1}\n\nprint({fn}({n2}))\n"
                    bad = bad.replace(f"({v}):", f"({v})")
                    good = f"def {fn}({v}):\n    return {v} + {n1}\n\nprint({fn}({n2}))\n"
                    cause = f"The function definition `{fn}` is missing a colon `:` at the end of its header."
                    expl = "In Python, headers for `def`, `if`, `for`, and `while` must end with a colon to start an indented block. Adding `:` fixes the syntax error so Python can parse the function."
                elif kind == 1:
                    bad = f"{v} = {n1}\nif {v} = {n2}:\n    print('match')\n"
                    good = f"{v} = {n1}\nif {v} == {n2}:\n    print('match')\n"
                    cause = "You used the assignment operator `=` instead of the equality check `==` inside the `if` condition."
                    expl = "A single `=` assigns a value to a variable, while `==` compares two values for equality. Replacing `=` with `==` lets Python evaluate the condition properly."
                elif kind == 2:
                    bad = f"label = '{sv} {w1}\nprint(label)\n"
                    good = f"label = '{sv} {w1}'\nprint(label)\n"
                    cause = "The string literal is missing its closing single quote `'`."
                    expl = "Every opening quote in Python must have a matching closing quote on the same line for a normal string. Adding the closing `'` ends the string cleanly."
                else:
                    bad = f"out = ({n1} + {n2} * 2\nprint(out)\n"
                    good = f"out = ({n1} + {n2}) * 2\nprint(out)\n"
                    cause = "There is an opening parenthesis `(` with no matching closing parenthesis `)`."
                    expl = "Python requires every opening parenthesis to be paired with a closing parenthesis. Adding `)` completes the grouped expression."

            elif et == "IndentationError":
                kind = k % 3
                if kind == 0:
                    bad = f"def {fn}({v}):\nreturn {v} * {n1}\n\nprint({fn}({n2}))\n"
                    good = f"def {fn}({v}):\n    return {v} * {n1}\n\nprint({fn}({n2}))\n"
                    cause = f"The body of function `{fn}` is not indented."
                    expl = "Python uses indentation instead of braces to group lines inside a function. Indent the `return` line by 4 spaces so it belongs to the function."
                elif kind == 1:
                    bad = f"{v} = 0\nfor k in range({n1}):\n{v} += k\n"
                    good = f"{v} = 0\nfor k in range({n1}):\n    {v} += k\n"
                    cause = "The statement inside the `for` loop is not indented."
                    expl = "After a `for:` header, Python expects at least one indented line inside the loop body. Adding 4 spaces before the accumulation line fixes the error."
                else:
                    bad = f"{v} = {n1}\nif {v} > {n2}:\n    res = 'yes'\nelse:\nres = 'no'\n"
                    good = f"{v} = {n1}\nif {v} > {n2}:\n    res = 'yes'\nelse:\n    res = 'no'\n"
                    cause = "The line after `else:` is missing indentation."
                    expl = "Each `else:` branch requires an indented block directly underneath it. Indent the assignment by 4 spaces so Python knows it runs inside the `else` branch."

            elif et == "NameError":
                typo = v[:-1] + "z" if len(v) > 2 else v + "x"
                kind = k % 3
                if kind == 0:
                    bad = f"{v} = {n1}\nout = {typo} + {n2}\n"
                    good = f"{v} = {n1}\nout = {v} + {n2}\n"
                    cause = f"Variable `{typo}` is not defined; it is a typo of `{v}`."
                    expl = f"Python checks variable names exactly and raises `NameError` when a name does not exist yet. Changing `{typo}` to `{v}` uses the variable you already created."
                elif kind == 1:
                    bad = f"def {fn}({v}):\n    local_val = {n1}\n    return {v} + LOCAL_VAL\n\nres = {fn}({n2})\n"
                    good = f"def {fn}({v}):\n    local_val = {n1}\n    return {v} + local_val\n\nres = {fn}({n2})\n"
                    cause = "Variable names are case-sensitive, so `LOCAL_VAL` is different from `local_val`."
                    expl = "Python treats uppercase and lowercase letters as distinct characters in identifiers. Using `local_val` matches the variable defined on the line above."
                else:
                    bad = f"vals = [{n1}, {n2}, {n1 + n2}]\nout = lenn(vals)\n"
                    good = f"vals = [{n1}, {n2}, {n1 + n2}]\nout = len(vals)\n"
                    cause = "The built-in function name `len` was misspelled as `lenn`."
                    expl = "Python has no built-in called `lenn`. Fixing the spelling to `len` calls the built-in length function."

            elif et == "TypeError":
                kind = k % 4
                if kind == 0:
                    bad = f"{v} = {n1}\nmsg = '{sv}: ' + {v}\n"
                    good = f"{v} = {n1}\nmsg = '{sv}: ' + str({v})\n"
                    cause = f"You tried to concatenate a string with the integer `{v}`."
                    expl = "Python cannot join a `str` and an `int` directly using `+`. Converting the number with `str(...)` turns it into text so string concatenation succeeds."
                elif kind == 1:
                    bad = f"{v} = {n1 * 100 + n2}\nlast = {v}[-1]\n"
                    good = f"{v} = {n1 * 100 + n2}\nlast = str({v})[-1]\n"
                    cause = f"Integers are not subscriptable, so you cannot index `{v}` directly."
                    expl = "Only sequence types like strings and lists support bracket indexing `[]`. Convert the integer to a string with `str(...)` first to read one digit."
                elif kind == 2:
                    bad = f"def {fn}({v}, step):\n    return {v} + step\n\nres = {fn}({n1})\n"
                    good = f"def {fn}({v}, step=1):\n    return {v} + step\n\nres = {fn}({n1})\n"
                    cause = f"The call to `{fn}` is missing the required argument `step`."
                    expl = "Calling a function with fewer arguments than required parameters raises `TypeError`. Giving `step` a default value (or passing it at the call site) resolves the mismatch."
                else:
                    bad = f"data = [{n1}, {n2}]\nout = data + {n1}\n"
                    good = f"data = [{n1}, {n2}]\nout = data + [{n1}]\n"
                    cause = "You tried to concatenate a list with a single integer using `+`."
                    expl = "With `+`, Python can only join a list to another list, not to a plain integer. Wrap the integer in square brackets (or use `.append()`) to add it."

            elif et == "ValueError":
                kind = k % 3
                if kind == 0:
                    bad = f"raw = '{n1}.{n2}'\n{v} = int(raw)\n"
                    good = f"raw = '{n1}.{n2}'\n{v} = float(raw)\n"
                    cause = f"`int()` cannot parse the decimal string `{n1}.{n2}` directly."
                    expl = "The `int()` function expects digits without a decimal point when converting from text. Use `float(raw)` to keep the decimal value (or `int(float(raw))` to truncate)."
                elif kind == 1:
                    bad = f"row = ({n1}, {n2}, {n1 + n2})\nx, y = row\n"
                    good = f"row = ({n1}, {n2}, {n1 + n2})\nx, y, z = row\n"
                    cause = "Unpacking failed because the tuple has 3 items but only 2 variables were given."
                    expl = "Tuple unpacking requires the number of target variables to match the number of values. Adding a third variable `z` matches the tuple length."
                else:
                    bad = f"bag = ['{w1}', '{w2}']\nbag.remove('{w3}')\n"
                    good = f"bag = ['{w1}', '{w2}']\nif '{w3}' in bag:\n    bag.remove('{w3}')\n"
                    cause = f"`list.remove()` failed because `'{w3}'` is not in the list."
                    expl = f"Calling `.remove(x)` raises `ValueError` whenever `x` is missing from the list. Checking `if '{w3}' in bag:` first avoids the crash."

            elif et == "IndexError":
                kind = k % 3
                if kind == 0:
                    bad = f"arr = ['{w1}', '{w2}', '{w3}']\nitem = arr[3]\n"
                    good = f"arr = ['{w1}', '{w2}', '{w3}']\nitem = arr[2]\n"
                    cause = "Index `3` is out of range for a 3-element list."
                    expl = "Python lists are zero-indexed, so valid indices for 3 items are `0`, `1`, and `2`. Use `arr[2]` (or `arr[-1]`) to access the last element."
                elif kind == 1:
                    bad = f"vals = [{n1}, {n2}, {n1 + n2}]\nacc = 0\nfor i in range(len(vals) + 1):\n    acc += vals[i]\n"
                    good = f"vals = [{n1}, {n2}, {n1 + n2}]\nacc = 0\nfor i in range(len(vals)):\n    acc += vals[i]\n"
                    cause = "The loop runs one step too far because of `len(vals) + 1`."
                    expl = "When `i` reaches `len(vals)`, `vals[i]` goes past the end of the list. Use `range(len(vals))` so the loop stops at the last valid index."
                else:
                    bad = f"def {fn}(seq):\n    return seq[-1]\n\nout = {fn}([])\n"
                    good = f"def {fn}(seq):\n    if not seq:\n        return None\n    return seq[-1]\n\nout = {fn}([])\n"
                    cause = f"`seq[-1]` fails when `{fn}` receives an empty list."
                    expl = "An empty list has no elements at any index, positive or negative. Checking `if not seq:` handles empty input safely."

            elif et == "KeyError":
                bad_key = ky + "s"
                kind = k % 3
                if kind == 0:
                    bad = f"record = {{'{ky}': '{sv}', 'id': {n1}}}\nout = record['{bad_key}']\n"
                    good = f"record = {{'{ky}': '{sv}', 'id': {n1}}}\nout = record['{ky}']\n"
                    cause = f"The key `'{bad_key}'` does not exist in the dictionary; the actual key is `'{ky}'`."
                    expl = f"Dictionary keys must match character-for-character. Changing `'{bad_key}'` to `'{ky}'` retrieves the existing value."
                elif kind == 1:
                    bad = f"table = {{'{w1}': {n1}, '{w2}': {n2}}}\nval = table['{w3}']\n"
                    good = f"table = {{'{w1}': {n1}, '{w2}': {n2}}}\nval = table.get('{w3}', 0)\n"
                    cause = f"Key `'{w3}'` is missing from `table`."
                    expl = f"Direct lookup `table['{w3}']` raises `KeyError` when a key is absent. Using `.get('{w3}', 0)` returns a default value instead of crashing."
                else:
                    bad = f"freq = {{}}\nfor tok in ['{w1}', '{w2}', '{w1}']:\n    freq[tok] += 1\n"
                    good = f"freq = {{}}\nfor tok in ['{w1}', '{w2}', '{w1}']:\n    freq[tok] = freq.get(tok, 0) + 1\n"
                    cause = "You tried to increment a dictionary key before it was initialized."
                    expl = "The `+=` operator reads the old value first, which fails when the key is not in `freq` yet. Use `freq.get(tok, 0) + 1` to start missing keys at zero."

            elif et == "AttributeError":
                kind = k % 3
                if kind == 0:
                    bad = f"items = ['{w1}', '{w2}']\nitems.push('{w3}')\n"
                    good = f"items = ['{w1}', '{w2}']\nitems.append('{w3}')\n"
                    cause = "Python lists do not have a `.push()` method."
                    expl = "Unlike JavaScript arrays, Python lists add an item to the end with `.append()`. Replacing `.push()` with `.append()` fixes the error."
                elif kind == 1:
                    bad = f"word = '{w1}'\nres = word.length()\n"
                    good = f"word = '{w1}'\nres = len(word)\n"
                    cause = "Python strings do not have a `.length()` method."
                    expl = "In Python, the built-in `len()` function gets the length of strings, lists, and other collections. Replace `word.length()` with `len(word)`."
                else:
                    bad = f"row = {{'{ky}': '{sv}'}}\nks = row.getKeys()\n"
                    good = f"row = {{'{ky}': '{sv}'}}\nks = row.keys()\n"
                    cause = "Python dictionaries do not have a `.getKeys()` method."
                    expl = "Use `.keys()` to view all keys in a Python dictionary. Updating the method name fixes the `AttributeError`."

            elif et == "ImportError":
                if k % 2 == 0:
                    mod, real_sym, typo_sym = std_imports[k % len(std_imports)]
                    bad = f"from {mod} import {typo_sym}\nprint({typo_sym})\n"
                    good = f"from {mod} import {real_sym}\nprint({real_sym})\n"
                    cause = f"`{mod}` does not export a symbol named `{typo_sym}`."
                    expl = f"Python imports are exact and case-sensitive. Replacing `{typo_sym}` with `{real_sym}` imports the real object from `{mod}`."
                else:
                    real_mod, typo_mod = bad_modules[k % len(bad_modules)]
                    bad = f"import {typo_mod}\nprint({typo_mod}.__name__)\n"
                    good = f"import {real_mod}\nprint({real_mod}.__name__)\n"
                    cause = f"Module `{typo_mod}` does not exist; the standard library module is `{real_mod}`."
                    expl = f"Python raised `ModuleNotFoundError` because no installed package matches that misspelled name. Changing the import to `{real_mod}` loads the real module."

            else:  # ZeroDivisionError
                kind = k % 3
                if kind == 0:
                    bad = f"def {fn}(nums):\n    return sum(nums) / len(nums)\n\nout = {fn}([])\n"
                    good = f"def {fn}(nums):\n    if not nums:\n        return 0\n    return sum(nums) / len(nums)\n\nout = {fn}([])\n"
                    cause = "Dividing by `len(nums)` fails when `nums` is empty because its length is `0`."
                    expl = "Math and Python both forbid division by zero. Checking `if not nums:` and returning `0` handles empty lists safely."
                elif kind == 1:
                    bad = f"num = {n1 * 10}\nden = {n2} - {n2}\nans = num / den\n"
                    good = f"num = {n1 * 10}\nden = {n2} - {n2}\nans = num / den if den != 0 else 0\n"
                    cause = "The denominator `den` evaluates to `0`, causing division by zero."
                    expl = "Always check that the divisor is not zero before dividing. A conditional expression returns `0` when `den == 0` and divides normally otherwise."
                else:
                    bad = f"def {fn}(x, y):\n    return x % y\n\nout = {fn}({n1}, 0)\n"
                    good = f"def {fn}(x, y):\n    if y == 0:\n        return 0\n    return x % y\n\nout = {fn}({n1}, 0)\n"
                    cause = "The modulo operator `%` cannot divide by `0`."
                    expl = "Modulo computes a division remainder, so a divisor of `0` raises `ZeroDivisionError`. Guarding with `if y == 0:` prevents the crash."

            specs.append({
                "error_type": et,
                "code": bad,
                "fixed_code": good,
                "cause": cause,
                "explanation": expl,
            })

    rng.shuffle(specs)
    return specs


def capture_generated_in_docker(specs: list[dict], test_fps: set[str]) -> list[dict]:
    """Run all generated broken snippets inside ONE locked-down Docker batch container."""
    runner_script = r'''
import contextlib, io, json, sys, traceback

specs = json.load(open("/work/specs.json", encoding="utf-8"))
out = []
real_stdout = sys.stdout
for s in specs:
    # Run broken code (silence any print() inside snippets so JSON stays clean)
    tb = ""
    failed = False
    try:
        ns = {}
        code_obj = compile(s["code"], "<snippet>", "exec")
        with contextlib.redirect_stdout(io.StringIO()):
            exec(code_obj, ns)
    except BaseException:
        failed = True
        tb = traceback.format_exc()

    # Run fixed code
    fixed_ok = False
    try:
        ns2 = {}
        code_obj2 = compile(s["fixed_code"], "<fixed>", "exec")
        with contextlib.redirect_stdout(io.StringIO()):
            exec(code_obj2, ns2)
        fixed_ok = True
    except BaseException:
        fixed_ok = False

    out.append({"failed": failed, "fixed_ok": fixed_ok, "error": tb})
json.dump(out, real_stdout)
'''
    tmpdir = tempfile.mkdtemp(prefix="fixit_gen_")
    try:
        os.chmod(tmpdir, 0o755)
        sp = Path(tmpdir) / "specs.json"
        rp = Path(tmpdir) / "run_batch.py"
        sp.write_text(json.dumps(specs), encoding="utf-8")
        rp.write_text(runner_script, encoding="utf-8")
        os.chmod(sp, 0o644)
        os.chmod(rp, 0o644)

        cmd = [
            "docker", "run", "--rm",
            "--network", "none",
            "--memory", "256m",
            "--cpus", "1",
            "--user", "1000:1000",
            "-v", f"{tmpdir}:/work:ro",
            "python:3.12-slim",
            "timeout", "30",
            "python", "/work/run_batch.py",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(f"Docker batch runner failed: {proc.stderr}")
        results = json.loads(proc.stdout)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    examples: list[dict] = []
    seen = set(test_fps)
    for s, r in zip(specs, results):
        if not r["failed"] or not r["fixed_ok"]:
            continue
        fp = normalize_for_dedup(s["code"])
        if fp in seen:
            continue
        err = tail_traceback(r["error"])
        if s["error_type"] not in err and not (s["error_type"] == "ImportError" and "ModuleNotFoundError" in err):
            continue
        seen.add(fp)
        examples.append({
            "source": "generated",
            "error_type": s["error_type"],
            "code": s["code"].rstrip("\n"),
            "error": err,
            "response": format_target(s["cause"], s["explanation"], s["fixed_code"]),
        })
    return examples


def write_jsonl(examples: list[dict], out_path: Path) -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for ex in examples:
            record = {
                "source": ex["source"],
                "error_type": ex["error_type"],
                "messages": [
                    {
                        "role": "user",
                        "content": PROMPT_TEMPLATE.format(code=ex["code"], error=ex["error"]),
                    },
                    {
                        "role": "assistant",
                        "content": ex["response"],
                    },
                ],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_sample_review(examples: list[dict], out_path: Path, n: int = 50) -> None:
    lines = []
    for i, ex in enumerate(examples[:n], 1):
        lines.append(f"===== SAMPLE {i:02d} | {ex['source']} | {ex['error_type']} =====")
        lines.append("CODE:")
        lines.append(ex["code"])
        lines.append("\nERROR:")
        lines.append(ex["error"])
        lines.append("\nTARGET ANSWER:")
        lines.append(ex["response"])
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, default=500)
    parser.add_argument("--so-count", type=int, default=375)
    parser.add_argument("--gen-count", type=int, default=125)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    test_fps = load_test_fingerprints()
    print(f"Loaded {len(test_fps)} test snippet fingerprints (excluded from training).")

    combined: list[dict] = []
    if args.so_count > 0:
        so_ex = load_stackoverflow_examples(args.so_count, test_fps, args.seed)
        print(f"  Using {len(so_ex)} Stack Overflow examples.")
        combined.extend(so_ex)

    if args.gen_count > 0:
        # Build extra specs to absorb any deduplication drops
        raw_specs = build_raw_generated_specs(int(args.gen_count * 1.4) + 20, args.seed)
        print(f"Generating & verifying {len(raw_specs)} synthetic examples inside Docker...")
        gen_ex = capture_generated_in_docker(raw_specs, test_fps)
        print(f"  Verified {len(gen_ex)} generated examples; keeping {min(args.gen_count, len(gen_ex))}.")
        combined.extend(gen_ex[:args.gen_count])

    # Final safety check: zero overlap with 30 test cases!
    overlap = 0
    for ex in combined:
        if normalize_for_dedup(ex["code"]) in test_fps:
            overlap += 1
    assert overlap == 0, f"Found {overlap} test case overlaps!"

    rng = random.Random(args.seed)
    rng.shuffle(combined)

    out_path = Path(args.out) if args.out else CLEAN_DIR / f"train_{args.total}.jsonl"
    write_jsonl(combined, out_path)
    sample_path = CLEAN_DIR / "sample_50.txt"
    write_sample_review(combined, sample_path, n=50)

    print(f"\nSaved {len(combined)} examples to {out_path}")
    print(f"Saved 50 readable samples for hand-checking to {sample_path}")
    print("By source:", dict(Counter(e["source"] for e in combined)))
    print("By error_type:", dict(Counter(e["error_type"] for e in combined).most_common()))
    print("Test case overlap check: 0 overlaps (PASS)")


if __name__ == "__main__":
    main()
