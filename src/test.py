"""Score a model on the 30 test snippets using a locked-down Docker container."""

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES_PATH = ROOT / "data" / "test" / "cases.json"
WIN_CURL = "/mnt/c/Windows/System32/curl.exe"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")

PROMPT_TEMPLATE = (
    "Explain this Python error and fix it in this exact format:\n"
    "Cause: one sentence\n"
    "Explanation: 2 to 4 simple sentences\n"
    "Fixed code: a single ```python code block with the complete fixed code\n\n"
    "Code:\n```python\n{code}\n```\n\n"
    "Error:\n```\n{error}\n```"
)


def run_in_docker(code: str) -> tuple[int, str, str]:
    """Run Python code ONLY inside a locked-down Docker container (SECURITY.md)."""
    tmpdir = tempfile.mkdtemp(prefix="fixit_sb_")
    try:
        os.chmod(tmpdir, 0o755)
        script_path = Path(tmpdir) / "fix.py"
        script_path.write_text(code, encoding="utf-8")
        os.chmod(script_path, 0o644)
        cmd = [
            "docker", "run", "--rm",
            "--network", "none",
            "--memory", "256m",
            "--cpus", "1",
            "--user", "1000:1000",
            "-v", f"{tmpdir}:/work:ro",
            "python:3.12-slim",
            "timeout", "10",
            "python", "/work/fix.py",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return proc.returncode, proc.stdout, proc.stderr
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def ask_ollama(model: str, prompt: str) -> tuple[str, float]:
    """Send prompt to local Ollama (uses Windows curl.exe via WSL interop if present)."""
    payload = json.dumps({
        "model": model,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_predict": 512},
        "messages": [{"role": "user", "content": prompt}],
    })
    t0 = time.time()
    curl_bin = WIN_CURL if Path(WIN_CURL).exists() else "curl"
    proc = subprocess.run(
        [
            curl_bin, "-sS", "--max-time", "120",
            "-X", "POST", f"{OLLAMA_URL}/api/chat",
            "-H", "Content-Type: application/json",
            "--data-binary", "@-",
        ],
        input=payload,
        capture_output=True,
        text=True,
        timeout=130,
    )
    elapsed = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Ollama call failed: {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    if "error" in data:
        raise RuntimeError(f"Ollama error: {data['error']}")
    return data["message"]["content"], elapsed


def extract_code(text: str) -> str:
    """Pull the last python/fenced code block from the model response."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip() + "\n"
    return ""


def verify_and_capture_errors() -> None:
    """Verify every broken case fails with its error type and every fix passes."""
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    print(f"Verifying {len(cases)} test cases inside Docker...")
    all_ok = True
    for c in cases:
        rc_bad, _, err_bad = run_in_docker(c["broken_code"])
        rc_good, _, err_good = run_in_docker(c["reference_fix"] + "\n" + c["check"] + "\n")
        c["error"] = err_bad.strip()
        bad_ok = rc_bad != 0 and (
            c["error_type"] in err_bad
            or (c["error_type"] == "ImportError" and "ModuleNotFoundError" in err_bad)
        )
        good_ok = rc_good == 0
        status = "OK" if (bad_ok and good_ok) else "FAIL"
        if status == "FAIL":
            all_ok = False
        print(f"  #{c['id']:02d} [{c['error_type']:<17}] broken_fails={bad_ok} fix_passes={good_ok} -> {status}")
        if not good_ok:
            print(f"      FIX ERR: {err_good.strip().splitlines()[-1] if err_good.strip() else 'unknown'}")
        if not bad_ok:
            print(f"      BAD ERR: {err_bad.strip().splitlines()[-1] if err_bad.strip() else 'no error'}")
    CASES_PATH.write_text(json.dumps(cases, indent=2), encoding="utf-8")
    if not all_ok:
        raise SystemExit("Some test cases failed verification!")
    print(f"All {len(cases)} test cases verified and real tracebacks saved to {CASES_PATH}")


def score_model(model: str, output_name: str | None = None) -> None:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if any(not c.get("error") for c in cases):
        raise SystemExit("Run with --verify-cases first to capture real Docker tracebacks.")

    print(f"Scoring model '{model}' on {len(cases)} test cases (Docker sandbox)...")
    results = []
    passed = 0
    by_type_ok = Counter()
    by_type_total = Counter()
    t_start = time.time()

    for c in cases:
        prompt = PROMPT_TEMPLATE.format(code=c["broken_code"].strip(), error=c["error"].strip())
        response, dt = ask_ollama(model, prompt)
        fix_code = extract_code(response)
        if not fix_code:
            rc, out, err = -1, "", "No code block found in model response"
        else:
            rc, out, err = run_in_docker(fix_code + "\n" + c["check"] + "\n")
        ok = rc == 0
        passed += int(ok)
        by_type_total[c["error_type"]] += 1
        if ok:
            by_type_ok[c["error_type"]] += 1
        last_line = err.strip().splitlines()[-1] if err.strip() else ""
        print(f"  #{c['id']:02d} [{c['error_type']:<17}] {'PASS' if ok else 'FAIL'} ({dt:.1f}s) {last_line[:60]}")
        results.append({
            "id": c["id"],
            "error_type": c["error_type"],
            "passed": ok,
            "seconds": round(dt, 2),
            "response": response,
            "extracted_code": fix_code,
            "stderr": err.strip(),
        })

    total_time = time.time() - t_start
    print("\n=== SUMMARY ===")
    print(f"Model: {model}")
    print(f"Fixed: {passed} / {len(cases)} ({100 * passed / len(cases):.1f}%)")
    print(f"Time:  {total_time:.1f}s")
    for et in sorted(by_type_total):
        print(f"  {et:<18} {by_type_ok[et]}/{by_type_total[et]}")

    tag = output_name or re.sub(r"[^a-zA-Z0-9._-]+", "_", model)
    out_path = ROOT / "data" / "test" / f"results_{tag}.json"
    out_path.write_text(
        json.dumps({
            "model": model,
            "passed": passed,
            "total": len(cases),
            "time_seconds": round(total_time, 1),
            "results": results,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"Saved detailed results to {out_path}")


def score_lora(lora_path: str, output_name: str = "fixit_500_lora") -> None:
    """Score a saved Unsloth LoRA adapter directly on the 30 test cases (Docker sandbox)."""
    from unsloth import FastLanguageModel
    import torch

    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if any(not c.get("error") for c in cases):
        raise SystemExit("Run with --verify-cases first to capture real Docker tracebacks.")

    print(f"Loading LoRA adapter from {lora_path} ...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=lora_path,
        max_seq_length=1024,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )
    FastLanguageModel.for_inference(model)
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)

    print(f"Scoring LoRA '{lora_path}' on {len(cases)} test cases (Docker sandbox)...")
    results = []
    passed = 0
    by_type_ok = Counter()
    by_type_total = Counter()
    t_start = time.time()

    for c in cases:
        prompt = PROMPT_TEMPLATE.format(code=c["broken_code"].strip(), error=c["error"].strip())
        msgs = [{"role": "user", "content": prompt}]
        try:
            rendered = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        inputs = text_tok(rendered, return_tensors="pt").to("cuda")
        t0 = time.time()
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=320,
                do_sample=False,
                pad_token_id=text_tok.eos_token_id,
            )
        dt = time.time() - t0
        gen_ids = out_ids[0][inputs["input_ids"].shape[-1]:]
        response = text_tok.decode(gen_ids, skip_special_tokens=True).strip()

        fix_code = extract_code(response)
        if not fix_code:
            rc, out, err = -1, "", "No code block found in model response"
        else:
            rc, out, err = run_in_docker(fix_code + "\n" + c["check"] + "\n")
        ok = rc == 0
        passed += int(ok)
        by_type_total[c["error_type"]] += 1
        if ok:
            by_type_ok[c["error_type"]] += 1
        last_line = err.strip().splitlines()[-1] if err.strip() else ""
        print(f"  #{c['id']:02d} [{c['error_type']:<17}] {'PASS' if ok else 'FAIL'} ({dt:.1f}s) {last_line[:60]}")
        results.append({
            "id": c["id"],
            "error_type": c["error_type"],
            "passed": ok,
            "seconds": round(dt, 2),
            "response": response,
            "extracted_code": fix_code,
            "stderr": err.strip(),
        })

    total_time = time.time() - t_start
    print("\n=== SUMMARY ===")
    print(f"Model: {lora_path}")
    print(f"Fixed: {passed} / {len(cases)} ({100 * passed / len(cases):.1f}%)")
    print(f"Time:  {total_time:.1f}s")
    for et in sorted(by_type_total):
        print(f"  {et:<18} {by_type_ok[et]}/{by_type_total[et]}")

    out_path = ROOT / "data" / "test" / f"results_{output_name}.json"
    out_path.write_text(
        json.dumps({
            "model": lora_path,
            "passed": passed,
            "total": len(cases),
            "time_seconds": round(total_time, 1),
            "results": results,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"Saved detailed results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-cases", action="store_true")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--lora", type=str, default=None)
    parser.add_argument("--output-name", type=str, default=None)
    args = parser.parse_args()
    if args.verify_cases:
        verify_and_capture_errors()
    if args.model:
        score_model(args.model, args.output_name)
    if args.lora:
        score_lora(args.lora, args.output_name or "fixit_500_lora")
    if not args.verify_cases and not args.model and not args.lora:
        parser.print_help()
