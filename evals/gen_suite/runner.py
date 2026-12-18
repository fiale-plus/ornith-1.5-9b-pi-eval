#!/usr/bin/env python3
"""Multi-language unseen target-class generalization benchmark runner.

Supports Python (unittest), Rust (cargo test --offline), Node.js (node --test),
and Bash/Git ops repos (with optional `setup_script` run before agent starts).
Includes active thermal guard on Linux (`--cool-acpitz`) between tasks.
"""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def load_tasks(paths):
    tasks = []
    for p in paths:
        pp = Path(p)
        spec = importlib.util.spec_from_file_location(pp.stem, pp)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        tasks.extend(mod.TASKS)
    return tasks


def read_acpitz_c():
    try:
        p = Path("/sys/class/thermal/thermal_zone0/temp")
        if p.exists():
            return int(p.read_text().strip()) / 1000.0
    except Exception:
        pass
    return None


def thermal_cooldown(max_c: float, min_sleep_s: int):
    if min_sleep_s > 0:
        time.sleep(min_sleep_s)
    if max_c <= 0:
        return
    waited = 0
    while waited < 180:
        t = read_acpitz_c()
        if t is None or t <= max_c:
            return
        print(f"  [thermal guard] acpitz={t:.1f}C > {max_c:.1f}C, cooling 15s...", flush=True)
        time.sleep(15)
        waited += 15


def materialize(task: dict, root: Path, use_ref: bool = False):
    for rel, content in task["files"].items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        if rel.endswith(".sh"):
            p.chmod(0o755)
    if task.get("setup_script"):
        subprocess.run(["bash", "-euo", "pipefail", "-c", task["setup_script"]], cwd=root, check=True, capture_output=True, text=True, timeout=30)
    if use_ref:
        for rel, content in task["ref_files"].items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            if rel.endswith(".sh"):
                p.chmod(0o755)


def verify(task: dict, root: Path):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    smoke_cmd = task["smoke_cmd"]
    hidden_cmd = task.get("hidden_cmd") or smoke_cmd

    r_sm = subprocess.run(smoke_cmd, cwd=root, env=env, capture_output=True, text=True, timeout=60)
    passed_smoke = (r_sm.returncode == 0)

    for rel, content in (task.get("hidden_tests") or {}).items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        if rel.endswith(".sh"):
            p.chmod(0o755)

    r_hi = subprocess.run(hidden_cmd, cwd=root, env=env, capture_output=True, text=True, timeout=60)
    passed_hidden = (r_hi.returncode == 0)
    err_tail = "" if passed_hidden else (r_hi.stderr + "\n" + r_hi.stdout).strip()[-240:]
    return passed_smoke, passed_hidden, err_tail


def self_check(tasks):
    ok = True
    for t in tasks:
        with tempfile.TemporaryDirectory(prefix=f"gchk_bad_{t['id']}_") as d1:
            materialize(t, Path(d1), use_ref=False)
            sm_b, hi_b, _ = verify(t, Path(d1))
        with tempfile.TemporaryDirectory(prefix=f"gchk_ref_{t['id']}_") as d2:
            materialize(t, Path(d2), use_ref=True)
            sm_r, hi_r, err_r = verify(t, Path(d2))
        status = "OK" if (not hi_b and sm_r and hi_r) else "FAIL"
        print(f"  {t['id']:26s} [{t.get('category','?'):10s}] {status:4s} init_hi={hi_b} ref_sm={sm_r} ref_hi={hi_r}")
        if status != "OK":
            ok = False
            print("    REF ERR:", err_r)
    if not ok:
        sys.exit(1)
    print(f"SELF-CHECK PASSED ({len(tasks)}/{len(tasks)} tasks)")


def run_task(task: dict, model: str, effort: str, timeout_s: int):
    tmp = tempfile.mkdtemp(prefix=f"gen_{task['id']}_")
    root = Path(tmp)
    try:
        materialize(task, root, use_ref=False)
        cmd = [
            "pi", "--mode", "json", "-p",
            "--model", model,
            "--thinking", effort,
            "--no-session", "--no-extensions", "--no-mcp", "--no-skills",
            "--no-prompt-templates", "--no-context-files", "--no-approve",
            "--tools", "read,bash,edit,write",
            task["prompt"],
        ]
        t0 = time.perf_counter()
        timed_out = False
        try:
            proc = subprocess.run(cmd, cwd=root, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s)
            raw = proc.stdout or ""
            rc = proc.returncode
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            b = exc.stdout or ""
            raw = b.decode("utf-8", "replace") if isinstance(b, bytes) else b
            rc = 124
        wall = time.perf_counter() - t0

        turns = tool_calls = tool_errors = edit_calls = edit_errors = write_calls = 0
        think_chars = in_tok = out_tok = 0
        for line in raw.splitlines():
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("type") != "message_end":
                continue
            msg = obj.get("message") or {}
            role = msg.get("role")
            if role == "assistant":
                turns += 1
                u = msg.get("usage") or {}
                in_tok += int(u.get("input", 0)) + int(u.get("cacheRead", 0))
                out_tok += int(u.get("output", 0))
                for blk in (msg.get("content") or []):
                    if not isinstance(blk, dict):
                        continue
                    bt = blk.get("type")
                    if bt == "toolCall":
                        tool_calls += 1
                        nm = blk.get("name")
                        if nm == "edit":
                            edit_calls += 1
                        elif nm == "write":
                            write_calls += 1
                    elif bt == "thinking":
                        think_chars += len(blk.get("thinking") or "")
            elif role == "toolResult":
                if msg.get("isError"):
                    tool_errors += 1
                    if msg.get("toolName") == "edit":
                        edit_errors += 1

        # Restore original public test files so agent cannot cheat by modifying tests
        for rel in (task.get("protected_files") or []):
            if rel in task["files"]:
                (root / rel).write_text(task["files"][rel], encoding="utf-8")

        passed_smoke, passed_hidden, err_tail = verify(task, root)
        return {
            "id": task["id"],
            "category": task.get("category", ""),
            "passed_smoke": passed_smoke,
            "passed": passed_hidden,
            "timed_out": timed_out,
            "turns": turns,
            "tool_calls": tool_calls,
            "tool_errors": tool_errors,
            "edit_calls": edit_calls,
            "edit_errors": edit_errors,
            "write_calls": write_calls,
            "think_chars": think_chars,
            "in_tok": in_tok,
            "out_tok": out_tok,
            "wall_s": round(wall, 2),
            "rc": rc,
            "err_tail": err_tail.replace("\n", " ")[:180],
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", nargs="+", required=True)
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--model", default="")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--cool-acpitz", type=float, default=65.0)
    ap.add_argument("--cool-sleep", type=int, default=25)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    tasks = load_tasks(args.batches)
    if args.self_check:
        self_check(tasks)
        return

    t0 = time.perf_counter()
    results = []
    for i, t in enumerate(tasks):
        if i > 0:
            thermal_cooldown(args.cool_acpitz, args.cool_sleep)
        r = run_task(t, args.model, args.effort, args.timeout)
        results.append(r)
        ac = read_acpitz_c()
        ac_s = f"{ac:.0f}C" if ac is not None else "n/a"
        print(
            f"  {r['id']:26s} [{r['category']:8s}] pass={str(r['passed']):5s} smk={str(r['passed_smoke']):5s} "
            f"tr={r['turns']:2d} ed={r['edit_calls']:2d}(err={r['edit_errors']}) out={r['out_tok']:5d} wall={r['wall_s']:5.1f}s acpitz={ac_s}",
            flush=True,
        )

    passed_n = sum(1 for r in results if r["passed"])
    summary = {
        "model": args.model,
        "effort": args.effort,
        "pass": f"{passed_n}/{len(results)}",
        "pass_pct": round(100.0 * passed_n / max(1, len(results)), 1),
        "timeouts": sum(1 for r in results if r["timed_out"]),
        "total_turns": sum(r["turns"] for r in results),
        "total_edit_calls": sum(r["edit_calls"] for r in results),
        "total_edit_errors": sum(r["edit_errors"] for r in results),
        "total_out_tok": sum(r["out_tok"] for r in results),
        "wall_total_s": round(time.perf_counter() - t0, 1),
        "results": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)


if __name__ == "__main__":
    main()
