#!/usr/bin/env python3
"""Deep unseen multi-file surgical-edit `pi` benchmark runner.

Runs `pi --mode json` on 8 multi-file mini-repos (each with public smoke tests
and hidden post-run verifier tests) across 1 or more runs/seeds.
"""

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from tasks_a import TASKS_A
from tasks_b import TASKS_B

ALL_TASKS = TASKS_A + TASKS_B


def materialize_repo(task, root: Path, use_ref: bool = False):
    for rel, content in task["files"].items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    if use_ref:
        for rel, content in task["ref_files"].items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")


def verify_repo(task, root: Path):
    smoke = subprocess.run(
        ["python3", "-m", "unittest", "discover", "-s", "tests"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=20,
    )
    passed_smoke = smoke.returncode == 0

    for rel, content in task["hidden_tests"].items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    hidden = subprocess.run(
        ["python3", "-m", "unittest", "discover", "-s", "tests"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=20,
    )
    passed_hidden = hidden.returncode == 0
    err_tail = "" if passed_hidden else (hidden.stderr + "\n" + hidden.stdout).strip()[-240:]
    return passed_smoke, passed_hidden, err_tail


def self_check():
    ok = True
    for t in ALL_TASKS:
        with tempfile.TemporaryDirectory(prefix=f"chk_bad_{t['id']}_") as d1:
            materialize_repo(t, Path(d1), use_ref=False)
            sm_b, hi_b, _ = verify_repo(t, Path(d1))
        with tempfile.TemporaryDirectory(prefix=f"chk_ref_{t['id']}_") as d2:
            materialize_repo(t, Path(d2), use_ref=True)
            sm_r, hi_r, err_r = verify_repo(t, Path(d2))
        loc = sum(len(v.splitlines()) for k, v in t["files"].items() if not k.startswith("tests/"))
        nfiles = sum(1 for k in t["files"] if not k.startswith("tests/"))
        status = "OK" if (not hi_b and sm_r and hi_r) else "FAIL"
        print(f"  {t['id']:24s} {status:4s} files={nfiles} src_loc={loc:3d} init_hidden={hi_b} ref_smoke={sm_r} ref_hidden={hi_r}")
        if status != "OK":
            ok = False
            print("    REF ERR:", err_r)
    if not ok:
        sys.exit(1)
    print(f"SELF-CHECK PASSED ({len(ALL_TASKS)}/{len(ALL_TASKS)} tasks)")


def run_attempt(task, run_idx, model, effort, timeout_s, save_trace_dir=None):
    tmp = tempfile.mkdtemp(prefix=f"pi_deep_{task['id']}_r{run_idx}_")
    root = Path(tmp)
    try:
        materialize_repo(task, root, use_ref=False)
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
            proc = subprocess.run(
                cmd,
                cwd=root,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            wall = time.perf_counter() - t0
            raw_stdout = proc.stdout or ""
            rc = proc.returncode
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            wall = time.perf_counter() - t0
            out_b = exc.stdout or ""
            raw_stdout = out_b.decode("utf-8", errors="replace") if isinstance(out_b, bytes) else out_b
            rc = 124

        if save_trace_dir:
            td = Path(save_trace_dir)
            td.mkdir(parents=True, exist_ok=True)
            (td / f"{task['id']}_r{run_idx}.jsonl").write_text(raw_stdout, encoding="utf-8")

        turns = tool_calls = tool_errors = 0
        edit_calls = edit_errors = write_calls = read_calls = bash_calls = 0
        think_chars = in_tok = out_tok = 0
        final_text = ""

        for line in raw_stdout.splitlines():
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
                        elif nm == "read":
                            read_calls += 1
                        elif nm == "bash":
                            bash_calls += 1
                    elif bt == "thinking":
                        think_chars += len(blk.get("thinking") or "")
                    elif bt == "text":
                        final_text = blk.get("text", "").strip()
            elif role == "toolResult":
                if msg.get("isError"):
                    tool_errors += 1
                    if msg.get("toolName") == "edit":
                        edit_errors += 1

        # Re-verify that tests/ wasn't modified by agent before scoring
        for rel, content in task["files"].items():
            if rel.startswith("tests/"):
                (root / rel).write_text(content, encoding="utf-8")

        passed_smoke, passed_hidden, err_tail = verify_repo(task, root)
        return {
            "id": task["id"],
            "run": run_idx,
            "passed_smoke": passed_smoke,
            "passed": passed_hidden,
            "turns": turns,
            "tool_calls": tool_calls,
            "tool_errors": tool_errors,
            "edit_calls": edit_calls,
            "edit_errors": edit_errors,
            "write_calls": write_calls,
            "read_calls": read_calls,
            "bash_calls": bash_calls,
            "think_chars": think_chars,
            "in_tok": in_tok,
            "out_tok": out_tok,
            "wall_s": round(wall, 2),
            "rc": rc,
            "snippet": ("TIMEOUT: " + final_text if timed_out else final_text).replace("\n", " ")[:120],
            "err_tail": ("TIMEOUT | " + err_tail if timed_out else err_tail).replace("\n", " ")[:160],
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--model", default="")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--save-traces", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.self_check:
        self_check()
        return

    if not args.model or not args.out:
        ap.error("--model and --out are required unless --self-check")

    tasks = ALL_TASKS
    if args.tasks:
        wanted = set(args.tasks.split(","))
        tasks = [t for t in ALL_TASKS if t["id"] in wanted]

    jobs = [(t, r) for r in range(1, args.runs + 1) for t in tasks]
    t0 = time.perf_counter()
    results = []

    if args.workers <= 1:
        for t, r in jobs:
            res = run_attempt(t, r, args.model, args.effort, args.timeout, args.save_traces or None)
            results.append(res)
            print(
                f"  r{res['run']} {res['id']:24s} pass={str(res['passed']):5s} smk={str(res['passed_smoke']):5s} "
                f"tr={res['turns']:2d} ed={res['edit_calls']:2d}(err={res['edit_errors']}) wr={res['write_calls']} "
                f"out={res['out_tok']:5d} wall={res['wall_s']:5.1f}s",
                flush=True,
            )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(run_attempt, t, r, args.model, args.effort, args.timeout, args.save_traces or None)
                for t, r in jobs
            ]
            for f in concurrent.futures.as_completed(futs):
                res = f.result()
                results.append(res)
                print(
                    f"  r{res['run']} {res['id']:24s} pass={str(res['passed']):5s} smk={str(res['passed_smoke']):5s} "
                    f"tr={res['turns']:2d} ed={res['edit_calls']:2d}(err={res['edit_errors']}) wr={res['write_calls']} "
                    f"out={res['out_tok']:5d} wall={res['wall_s']:5.1f}s",
                    flush=True,
                )

    results.sort(key=lambda x: (x["run"], x["id"]))
    wall_tot = time.perf_counter() - t0
    passed_n = sum(1 for r in results if r["passed"])
    by_task = {}
    for r in results:
        by_task.setdefault(r["id"], []).append(r["passed"])
    pass_all = sum(1 for v in by_task.values() if all(v))

    summary = {
        "model": args.model,
        "effort": args.effort,
        "runs": args.runs,
        "workers": args.workers,
        "wall_total_s": round(wall_tot, 2),
        "attempts_pass": f"{passed_n}/{len(results)}",
        "avg_pass_pct": round(100.0 * passed_n / max(1, len(results)), 1),
        "pass_all_runs": f"{pass_all}/{len(by_task)}",
        "total_turns": sum(r["turns"] for r in results),
        "total_tool_calls": sum(r["tool_calls"] for r in results),
        "total_tool_errors": sum(r["tool_errors"] for r in results),
        "total_edit_calls": sum(r["edit_calls"] for r in results),
        "total_edit_errors": sum(r["edit_errors"] for r in results),
        "total_write_calls": sum(r["write_calls"] for r in results),
        "total_think_chars": sum(r["think_chars"] for r in results),
        "total_in_tok": sum(r["in_tok"] for r in results),
        "total_out_tok": sum(r["out_tok"] for r in results),
        "out_tok_per_solve": round(sum(r["out_tok"] for r in results) / max(1, passed_n), 1),
        "results": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)


if __name__ == "__main__":
    main()
