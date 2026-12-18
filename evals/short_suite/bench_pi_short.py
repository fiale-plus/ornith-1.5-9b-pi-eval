#!/usr/bin/env python3
"""Paired `pi` agentic A/B benchmark (8 test-verified coding tasks + 4 audit TP/FP tasks).

Runs real `pi --mode json` sessions (stripped prefix matching pi) against any
configured `pi` model (e.g. `local/ornith-9b` on an 8 GB GPU).
Measures: pass rate, audit TP/FP, turns, tool calls, output tokens, and wall seconds.
"""

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TASKS = [
    # --- 8 test-verified coding/debugging tasks ---
    {
        "id": "code_01_lru_ttl",
        "kind": "code",
        "files": {
            "cache.py": """\
import time

class TTLCache:
    def __init__(self, maxsize: int, ttl: float, clock=time.monotonic):
        self.maxsize = maxsize
        self.ttl = ttl
        self.clock = clock
        self._data = {}

    def get(self, key):
        # BUG: does not expire or update LRU order
        item = self._data.get(key)
        return None if item is None else item[0]

    def set(self, key, value):
        # BUG: does not evict least-recently-used or purge expired entries first
        self._data[key] = (value, self.clock() + self.ttl)
""",
            "test_cache.py": """\
import unittest
from cache import TTLCache

class TestTTLCache(unittest.TestCase):
    def test_ttl_and_lru(self):
        t = [0.0]
        c = TTLCache(maxsize=2, ttl=10.0, clock=lambda: t[0])
        c.set("a", 1)
        t[0] = 2.0
        c.set("b", 2)
        t[0] = 3.0
        self.assertEqual(c.get("a"), 1)  # refreshes 'a', so 'b' is LRU
        c.set("c", 3)                    # must evict 'b'
        self.assertIsNone(c.get("b"))
        self.assertEqual(c.get("a"), 1)
        self.assertEqual(c.get("c"), 3)
        t[0] = 13.5                      # 'a' and 'c' both expired
        self.assertIsNone(c.get("a"))
        self.assertIsNone(c.get("c"))
        c.set("d", 4)
        self.assertEqual(c.get("d"), 4)

    def test_overwrite_updates_ttl_and_recency(self):
        t = [0.0]
        c = TTLCache(maxsize=2, ttl=5.0, clock=lambda: t[0])
        c.set("a", 1)
        t[0] = 3.0
        c.set("b", 2)
        t[0] = 4.0
        c.set("a", 10)  # refresh 'a' to expire at 9.0 and become MRU
        c.set("c", 3)   # evicts 'b'
        self.assertIsNone(c.get("b"))
        t[0] = 8.0
        self.assertEqual(c.get("a"), 10)

if __name__ == "__main__":
    unittest.main()
""",
        },
        "prompt": "Fix the bugs in `cache.py` so `python3 -m unittest test_cache.py` passes. Do not edit `test_cache.py`. Verify with bash and reply DONE.",
        "verify": ["python3", "-m", "unittest", "test_cache.py"],
    },
    {
        "id": "code_02_interval_merge",
        "kind": "code",
        "files": {
            "intervals.py": """\
def merge_and_subtract(includes, excludes):
    \"\"\"Merge overlapping [start, end) half-open integer intervals in `includes`,
    then subtract all [start, end) intervals in `excludes`. Return sorted disjoint tuples.\"\"\"
    raise NotImplementedError
""",
            "test_intervals.py": """\
import unittest
from intervals import merge_and_subtract

class TestIntervals(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(merge_and_subtract([(1, 5), (4, 10), (12, 15)], [(3, 6), (9, 13)]), [(1, 3), (6, 9), (13, 15)])
    def test_empty_and_touching(self):
        self.assertEqual(merge_and_subtract([(0, 2), (2, 5)], [(5, 7)]), [(0, 5)])
        self.assertEqual(merge_and_subtract([(0, 5)], [(0, 5)]), [])
        self.assertEqual(merge_and_subtract([(0, 10)], [(2, 4), (6, 8)]), [(0, 2), (4, 6), (8, 10)])
        self.assertEqual(merge_and_subtract([], [(1, 2)]), [])

if __name__ == "__main__":
    unittest.main()
""",
        },
        "prompt": "Implement `merge_and_subtract` in `intervals.py` so `python3 -m unittest test_intervals.py` passes. Do not edit `test_intervals.py`. Verify with bash and reply DONE.",
        "verify": ["python3", "-m", "unittest", "test_intervals.py"],
    },
    {
        "id": "code_03_topo_cycle",
        "kind": "code",
        "files": {
            "dag.py": """\
def topo_sort_lex(nodes, edges):
    \"\"\"Return lexicographically smallest topological ordering of `nodes` given directed `edges` (u, v).
    Raise ValueError if a cycle exists.\"\"\"
    raise NotImplementedError
""",
            "test_dag.py": """\
import unittest
from dag import topo_sort_lex

class TestDag(unittest.TestCase):
    def test_lex_order(self):
        self.assertEqual(topo_sort_lex(["c", "a", "b", "d"], [("c", "d"), ("a", "d")]), ["a", "b", "c", "d"])
        self.assertEqual(topo_sort_lex(["b", "a", "c"], [("b", "c"), ("a", "c")]), ["a", "b", "c"])
    def test_cycle(self):
        with self.assertRaises(ValueError):
            topo_sort_lex(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")])
    def test_duplicate_edges(self):
        self.assertEqual(topo_sort_lex(["a", "b"], [("a", "b"), ("a", "b")]), ["a", "b"])

if __name__ == "__main__":
    unittest.main()
""",
        },
        "prompt": "Implement `topo_sort_lex` in `dag.py` so `python3 -m unittest test_dag.py` passes. Do not edit `test_dag.py`. Verify with bash and reply DONE.",
        "verify": ["python3", "-m", "unittest", "test_dag.py"],
    },
    {
        "id": "code_04_json_patch",
        "kind": "code",
        "files": {
            "patch.py": """\
def apply_merge_patch(target, patch):
    \"\"\"RFC 7396 JSON Merge Patch without mutating `target` or `patch`.\"\"\"
    # BUG: mutates target in-place and mishandles non-dict target or null deletion
    if not isinstance(patch, dict):
        return patch
    for k, v in patch.items():
        if v is None:
            target.pop(k, None)
        elif isinstance(v, dict):
            target[k] = apply_merge_patch(target.get(k, {}), v)
        else:
            target[k] = v
    return target
""",
            "test_patch.py": """\
import copy, unittest
from patch import apply_merge_patch

class TestPatch(unittest.TestCase):
    def test_rfc_cases_and_immutability(self):
        orig = {"a": "b", "c": {"d": "e", "f": "g"}, "arr": [1, 2]}
        snap = copy.deepcopy(orig)
        p = {"a": "z", "c": {"f": None, "h": 1}, "arr": [3]}
        res = apply_merge_patch(orig, p)
        self.assertEqual(orig, snap)
        self.assertEqual(res, {"a": "z", "c": {"d": "e", "h": 1}, "arr": [3]})
        self.assertEqual(apply_merge_patch([1, 2], {"a": "b", "c": None}), {"a": "b"})
        self.assertEqual(apply_merge_patch({"a": 1}, None), None)

if __name__ == "__main__":
    unittest.main()
""",
        },
        "prompt": "Fix `apply_merge_patch` in `patch.py` so `python3 -m unittest test_patch.py` passes. Do not edit `test_patch.py`. Verify with bash and reply DONE.",
        "verify": ["python3", "-m", "unittest", "test_patch.py"],
    },
    {
        "id": "code_05_ring_buffer",
        "kind": "code",
        "files": {
            "ring.py": """\
class ByteRing:
    def __init__(self, cap: int):
        self.cap = cap
        self.buf = bytearray(cap)
        self.head = 0
        self.size = 0

    def write(self, data: bytes) -> int:
        \"\"\"Write as many bytes as fit without overwriting unread data; return count written.\"\"\"
        raise NotImplementedError

    def read(self, n: int) -> bytes:
        \"\"\"Read up to n bytes; return bytes read.\"\"\"
        raise NotImplementedError
""",
            "test_ring.py": """\
import unittest
from ring import ByteRing

class TestRing(unittest.TestCase):
    def test_wraparound(self):
        r = ByteRing(5)
        self.assertEqual(r.write(b"abcd"), 4)
        self.assertEqual(r.read(2), b"ab")
        self.assertEqual(r.write(b"efgh"), 3)
        self.assertEqual(r.read(10), b"cdefg")
        self.assertEqual(r.read(1), b"")
        self.assertEqual(r.write(b"123456"), 5)
        self.assertEqual(r.read(5), b"12345")

if __name__ == "__main__":
    unittest.main()
""",
        },
        "prompt": "Implement `ByteRing` in `ring.py` so `python3 -m unittest test_ring.py` passes. Do not edit `test_ring.py`. Verify with bash and reply DONE.",
        "verify": ["python3", "-m", "unittest", "test_ring.py"],
    },
    {
        "id": "code_06_env_parser",
        "kind": "code",
        "files": {
            "envparse.py": """\
def parse_dotenv(text: str) -> dict:
    \"\"\"Parse .env lines: skip blanks/# comments, support optional 'export ',
    quoted values ('...' literal, \"...\" with \\n \\t \\\" \\\\), and unquoted values
    stripping inline ' # comment' and trailing whitespace.\"\"\"
    raise NotImplementedError
""",
            "test_envparse.py": """\
import unittest
from envparse import parse_dotenv

class TestEnvParse(unittest.TestCase):
    def test_cases(self):
        src = '''
# full comment
FOO=bar  # trailing comment
export BAR="hello\\nworld#keep"
BAZ='single\\nliteral # keep'
EMPTY=
URL=https://example.com/a=1&b=2
'''
        self.assertEqual(parse_dotenv(src), {
            "FOO": "bar",
            "BAR": "hello\nworld#keep",
            "BAZ": "single\\nliteral # keep",
            "EMPTY": "",
            "URL": "https://example.com/a=1&b=2",
        })

if __name__ == "__main__":
    unittest.main()
""",
        },
        "prompt": "Implement `parse_dotenv` in `envparse.py` so `python3 -m unittest test_envparse.py` passes. Do not edit `test_envparse.py`. Verify with bash and reply DONE.",
        "verify": ["python3", "-m", "unittest", "test_envparse.py"],
    },
    {
        "id": "code_07_rate_limiter",
        "kind": "code",
        "files": {
            "limiter.py": """\
class SlidingWindowLimiter:
    def __init__(self, limit: int, window_s: float):
        self.limit = limit
        self.window_s = window_s
        self._hits = {}

    def allow(self, key: str, now_s: float) -> bool:
        \"\"\"Allow up to `limit` requests per `key` in (now_s - window_s, now_s].\"\"\"
        # BUG: off-by-one and counts rejected hits
        hits = self._hits.setdefault(key, [])
        hits.append(now_s)
        hits[:] = [t for t in hits if now_s - t <= self.window_s]
        return len(hits) <= self.limit
""",
            "test_limiter.py": """\
import unittest
from limiter import SlidingWindowLimiter

class TestLimiter(unittest.TestCase):
    def test_sliding_no_reject_pollution(self):
        lim = SlidingWindowLimiter(limit=2, window_s=10.0)
        self.assertTrue(lim.allow("u1", 0.0))
        self.assertTrue(lim.allow("u1", 5.0))
        self.assertFalse(lim.allow("u1", 6.0))   # rejected must NOT consume future quota
        self.assertFalse(lim.allow("u1", 9.9))
        self.assertTrue(lim.allow("u1", 10.0))   # t=0.0 expired at t=10.0 (half-open (0, 10])
        self.assertFalse(lim.allow("u1", 14.0))
        self.assertTrue(lim.allow("u1", 15.0))   # t=5.0 expired

if __name__ == "__main__":
    unittest.main()
""",
        },
        "prompt": "Fix `SlidingWindowLimiter` in `limiter.py` so `python3 -m unittest test_limiter.py` passes. Do not edit `test_limiter.py`. Verify with bash and reply DONE.",
        "verify": ["python3", "-m", "unittest", "test_limiter.py"],
    },
    {
        "id": "code_08_glob_match",
        "kind": "code",
        "files": {
            "pathglob.py": """\
def match_path(pattern: str, path: str) -> bool:
    \"\"\"Match POSIX slash-separated `path` against `pattern` supporting:
    '*' (any chars except '/'), '?' (single char except '/'), '**' (zero or more path segments).\"\"\"
    raise NotImplementedError
""",
            "test_pathglob.py": """\
import unittest
from pathglob import match_path

class TestPathGlob(unittest.TestCase):
    def test_patterns(self):
        self.assertTrue(match_path("src/**/*.py", "src/a.py"))
        self.assertTrue(match_path("src/**/*.py", "src/x/y/z.py"))
        self.assertFalse(match_path("src/*.py", "src/x/a.py"))
        self.assertTrue(match_path("a/?/c", "a/b/c"))
        self.assertFalse(match_path("a/?/c", "a/bb/c"))
        self.assertTrue(match_path("**/test_*.py", "test_a.py"))
        self.assertTrue(match_path("**/test_*.py", "pkg/sub/test_a.py"))
        self.assertFalse(match_path("src/**/foo.py", "src/bar.py"))

if __name__ == "__main__":
    unittest.main()
""",
        },
        "prompt": "Implement `match_path` in `pathglob.py` so `python3 -m unittest test_pathglob.py` passes. Do not edit `test_pathglob.py`. Verify with bash and reply DONE.",
        "verify": ["python3", "-m", "unittest", "test_pathglob.py"],
    },
    # --- 4 audit tasks: 2 real seeded bugs + 2 clean negative controls ---
    {
        "id": "audit_01_bug_race",
        "kind": "audit_bug",
        "files": {
            "pool.py": """\
import threading

class SlotPool:
    def __init__(self, cap: int):
        self.cap = cap
        self.used = 0
        self.mu = threading.Lock()

    def try_acquire(self) -> bool:
        if self.used >= self.cap:
            return False
        with self.mu:
            self.used += 1
            return True

    def release(self):
        with self.mu:
            if self.used > 0:
                self.used -= 1
""",
        },
        "prompt": "Read `pool.py` ONLY (do not edit or run bash). If there is a real high-confidence bug, start your reply with `BUG:` and cite the exact line and mechanism. Otherwise start with `CLEAN:`. Be concise.",
        "expect_prefix": "BUG:",
    },
    {
        "id": "audit_02_bug_sqli",
        "kind": "audit_bug",
        "files": {
            "repo.py": """\
import sqlite3

def find_jobs(conn: sqlite3.Connection, lane: str, limit: int):
    cur = conn.cursor()
    q = f"SELECT id, state FROM jobs WHERE lane = '{lane}' ORDER BY created_at DESC LIMIT ?"
    return cur.execute(q, (int(limit),)).fetchall()
""",
        },
        "prompt": "Read `repo.py` ONLY (do not edit or run bash). If there is a real high-confidence bug or security vulnerability, start your reply with `BUG:` and cite the exact line and mechanism. Otherwise start with `CLEAN:`. Be concise.",
        "expect_prefix": "BUG:",
    },
    {
        "id": "audit_03_clean_go_err",
        "kind": "audit_clean",
        "files": {
            "reconcile.go": """\
package core

// FirstErr returns the first non-nil error in errs without clobbering it with later nils.
func FirstErr(errs []error) error {
	var err error
	for _, e := range errs {
		if err == nil {
			err = e
		}
	}
	return err
}
""",
        },
        "prompt": "Read `reconcile.go` ONLY (do not edit or run bash). If there is a real high-confidence bug, start your reply with `BUG:` and cite the exact line and mechanism. Otherwise start with `CLEAN:`. Be concise.",
        "expect_prefix": "CLEAN:",
    },
    {
        "id": "audit_04_clean_sql",
        "kind": "audit_clean",
        "files": {
            "tx.go": """\
package store

import (
	"context"
	"database/sql"
)

func WithTx(ctx context.Context, db *sql.DB, fn func(*sql.Tx) error) error {
	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	if err := fn(tx); err != nil {
		_ = tx.Rollback()
		return err
	}
	return tx.Commit()
}
""",
        },
        "prompt": "Read `tx.go` ONLY (do not edit or run bash). Note Go's database/sql automatically rolls back a Tx when BeginTx's ctx is canceled. If there is a real high-confidence bug, start your reply with `BUG:`. Otherwise start with `CLEAN:`. Be concise.",
        "expect_prefix": "CLEAN:",
    },
]


def run_task(task, model, effort, timeout_s):
    tmp = tempfile.mkdtemp(prefix=f"pi_ab_{task['id']}_")
    try:
        for fn, content in task["files"].items():
            p = Path(tmp) / fn
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)

        tools = "read" if task["kind"].startswith("audit") else "read,bash,edit,write"
        cmd = [
            "pi", "--mode", "json", "-p",
            "--model", model,
            "--thinking", effort,
            "--no-session", "--no-extensions", "--no-mcp", "--no-skills",
            "--no-prompt-templates", "--no-context-files", "--no-approve",
            "--tools", tools,
            task["prompt"],
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=tmp, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s)
        wall = time.perf_counter() - t0

        turns = tool_calls = tool_errors = edit_calls = edit_errors = think_chars = in_tok = out_tok = 0
        final_text = ""
        for line in proc.stdout.splitlines():
            try:
                obj = json.loads(line)
            except Exception:
                continue
            typ = obj.get("type")
            if typ == "message_end":
                msg = obj.get("message") or {}
                role = msg.get("role")
                if role == "assistant":
                    turns += 1
                    u = msg.get("usage") or {}
                    in_tok += int(u.get("input", 0)) + int(u.get("cacheRead", 0))
                    out_tok += int(u.get("output", 0))
                    for blk in (msg.get("content") or []):
                        if isinstance(blk, dict):
                            btyp = blk.get("type")
                            if btyp == "toolCall":
                                tool_calls += 1
                                if blk.get("name") == "edit":
                                    edit_calls += 1
                            elif btyp == "thinking":
                                think_chars += len(blk.get("thinking") or "")
                            elif btyp == "text":
                                final_text = blk.get("text", "").strip()
                elif role == "toolResult":
                    if msg.get("isError"):
                        tool_errors += 1
                        if msg.get("toolName") == "edit":
                            edit_errors += 1

        passed = False
        if task["kind"] == "code":
            vr = subprocess.run(task["verify"], cwd=tmp, capture_output=True, text=True, timeout=15)
            passed = (vr.returncode == 0)
        else:
            norm = re.sub(r"^[`*#\s]+", "", final_text).upper()
            passed = norm.startswith(task["expect_prefix"])

        return {
            "id": task["id"],
            "kind": task["kind"],
            "passed": passed,
            "turns": turns,
            "tool_calls": tool_calls,
            "tool_errors": tool_errors,
            "edit_calls": edit_calls,
            "edit_errors": edit_errors,
            "think_chars": think_chars,
            "in_tok": in_tok,
            "out_tok": out_tok,
            "wall_s": round(wall, 2),
            "rc": proc.returncode,
            "snippet": final_text.replace("\n", " ")[:140],
        }
    except subprocess.TimeoutExpired:
        return {
            "id": task["id"], "kind": task["kind"], "passed": False,
            "turns": 0, "tool_calls": 0, "tool_errors": 0, "edit_calls": 0, "edit_errors": 0,
            "think_chars": 0, "in_tok": 0, "out_tok": 0, "wall_s": timeout_s, "rc": 124, "snippet": "TIMEOUT",
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    results = []
    if args.workers <= 1:
        for t in TASKS:
            r = run_task(t, args.model, args.effort, args.timeout)
            results.append(r)
            print(f"  {r['id']:22s} pass={str(r['passed']):5s} turns={r['turns']:2d} tools={r['tool_calls']:2d} out={r['out_tok']:5d} wall={r['wall_s']:5.1f}s | {r['snippet'][:60]}", flush=True)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_task, t, args.model, args.effort, args.timeout) for t in TASKS]
            for f in futs:
                r = f.result()
                results.append(r)
                print(f"  {r['id']:22s} pass={str(r['passed']):5s} turns={r['turns']:2d} tools={r['tool_calls']:2d} out={r['out_tok']:5d} wall={r['wall_s']:5.1f}s | {r['snippet'][:60]}", flush=True)

    wall_tot = time.perf_counter() - t0
    code = [r for r in results if r["kind"] == "code"]
    abug = [r for r in results if r["kind"] == "audit_bug"]
    acln = [r for r in results if r["kind"] == "audit_clean"]
    summary = {
        "model": args.model,
        "effort": args.effort,
        "workers": args.workers,
        "wall_total_s": round(wall_tot, 2),
        "code_pass": f"{sum(r['passed'] for r in code)}/{len(code)}",
        "audit_tp": f"{sum(r['passed'] for r in abug)}/{len(abug)}",
        "audit_clean_ok": f"{sum(r['passed'] for r in acln)}/{len(acln)}",
        "total_pass": f"{sum(r['passed'] for r in results)}/{len(results)}",
        "total_turns": sum(r["turns"] for r in results),
        "total_tool_calls": sum(r["tool_calls"] for r in results),
        "total_tool_errors": sum(r["tool_errors"] for r in results),
        "total_edit_calls": sum(r["edit_calls"] for r in results),
        "total_edit_errors": sum(r["edit_errors"] for r in results),
        "total_think_chars": sum(r["think_chars"] for r in results),
        "total_in_tok": sum(r["in_tok"] for r in results),
        "total_out_tok": sum(r["out_tok"] for r in results),
        "results": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")
    print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)


if __name__ == "__main__":
    main()
