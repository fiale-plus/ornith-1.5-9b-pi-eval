"""Tasks 5-8 of the unseen multi-file surgical-edit pi benchmark suite."""

TASKS_B = [
    # ------------------------------------------------------------------
    # 5. Multi-file Unified Diff Parser + Atomic Multi-File Applier
    # ------------------------------------------------------------------
    {
        "id": "deep_05_patch_engine",
        "prompt": (
            "Inspect this multi-file patch applier (`diffparse.py`, `applier.py`, `rollback.py`, `tests/test_smoke.py`). "
            "Use `read` and surgical `edit` (avoid rewriting whole files with `write`) to fix all bugs so "
            "`python3 -m unittest discover -s tests` passes AND all patching invariants hold:\n"
            "1) Applying multiple hunks to the same file must account for cumulative line-count deltas from earlier hunks.\n"
            "2) Applying a multi-file patch must be atomic: if any hunk on a later file fails to match context, ALL earlier modified files must be restored to their exact original bytes.\n"
            "3) Context/removed lines must be verified against the target file before replacing; mismatches must raise `PatchError`.\n"
            "Do not edit files under `tests/`. Verify with bash and reply DONE."
        ),
        "files": {
            "diffparse.py": '''\
import re
from dataclasses import dataclass, field
from typing import List

HUNK_RE = re.compile(r"^@@ -(\\d+)(?:,(\\d+))? \\+(\\d+)(?:,(\\d+))? @@")


class PatchError(Exception):
    pass


@dataclass
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: List[str] = field(default_factory=list)


@dataclass
class FilePatch:
    old_path: str
    new_path: str
    hunks: List[Hunk] = field(default_factory=list)


def parse_unified_diff(diff_text: str) -> List[FilePatch]:
    patches: List[FilePatch] = []
    cur_file: FilePatch | None = None
    cur_hunk: Hunk | None = None
    for raw in diff_text.splitlines():
        if raw.startswith("--- "):
            old_p = raw[4:].strip()
            if old_p.startswith("a/"):
                old_p = old_p[2:]
            cur_file = FilePatch(old_path=old_p, new_path=old_p)
            patches.append(cur_file)
            cur_hunk = None
        elif raw.startswith("+++ ") and cur_file is not None:
            new_p = raw[4:].strip()
            if new_p.startswith("b/"):
                new_p = new_p[2:]
            cur_file.new_path = new_p
        elif raw.startswith("@@ ") and cur_file is not None:
            m = HUNK_RE.match(raw)
            if not m:
                raise PatchError(f"invalid hunk header: {raw}")
            cur_hunk = Hunk(
                old_start=int(m.group(1)),
                old_count=int(m.group(2)) if m.group(2) is not None else 1,
                new_start=int(m.group(3)),
                new_count=int(m.group(4)) if m.group(4) is not None else 1,
            )
            cur_file.hunks.append(cur_hunk)
        elif cur_hunk is not None and raw[:1] in (" ", "+", "-"):
            cur_hunk.lines.append(raw)
    return patches
''',
            "rollback.py": '''\
from pathlib import Path
from typing import Dict


class FileBackup:
    """Captures original file contents for atomic rollback."""

    def __init__(self) -> None:
        self._saved: Dict[Path, bytes] = {}

    def record(self, path: Path) -> None:
        if path not in self._saved and path.exists():
            self._saved[path] = path.read_bytes()

    def restore_all(self) -> None:
        for path, data in self._saved.items():
            path.write_bytes(data)
''',
            "applier.py": '''\
from pathlib import Path
from typing import List

from diffparse import FilePatch, Hunk, PatchError, parse_unified_diff
from rollback import FileBackup


def apply_hunks_to_lines(lines: List[str], hunks: List[Hunk]) -> List[str]:
    result = list(lines)
    for h in hunks:
        idx = max(0, h.old_start - 1)
        old_block: List[str] = []
        new_block: List[str] = []
        for entry in h.lines:
            tag, text = entry[0], entry[1:]
            if tag == " ":
                old_block.append(text)
                new_block.append(text)
            elif tag == "-":
                old_block.append(text)
            elif tag == "+":
                new_block.append(text)
        result[idx : idx + len(old_block)] = new_block
    return result


def apply_patch_set(root: Path, diff_text: str) -> List[str]:
    """Apply unified diff across files under `root` atomically; return modified rel paths."""
    patches: List[FilePatch] = parse_unified_diff(diff_text)
    backup = FileBackup()
    modified: List[str] = []
    for fp in patches:
        target = root / fp.new_path
        if not target.exists():
            raise PatchError(f"target missing: {fp.new_path}")
        orig_text = target.read_text(encoding="utf-8")
        had_trailing_nl = orig_text.endswith("\\n")
        orig_lines = orig_text.splitlines()
        new_lines = apply_hunks_to_lines(orig_lines, fp.hunks)
        out = "\\n".join(new_lines) + ("\\n" if had_trailing_nl else "")
        target.write_text(out, encoding="utf-8")
        modified.append(fp.new_path)
    return modified
''',
            "tests/test_smoke.py": '''\
import tempfile
import unittest
from pathlib import Path

from applier import apply_patch_set


class TestSmokePatch(unittest.TestCase):
    def test_single_hunk(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.txt"
            p.write_text("one\\ntwo\\nthree\\n", encoding="utf-8")
            diff = "--- a/a.txt\\n+++ b/a.txt\\n@@ -1,3 +1,3 @@\\n one\\n-two\\n+TWO\\n three\\n"
            apply_patch_set(Path(d), diff)
            self.assertEqual(p.read_text(encoding="utf-8"), "one\\nTWO\\nthree\\n")


if __name__ == "__main__":
    unittest.main()
''',
        },
        "hidden_tests": {
            "tests/test_hidden_patch.py": '''\
import tempfile
import unittest
from pathlib import Path

from applier import apply_patch_set
from diffparse import PatchError


class TestHiddenPatch(unittest.TestCase):
    def test_multi_hunk_cumulative_offset(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "f.txt"
            p.write_text("L1\\nL2\\nL3\\nL4\\nL5\\nL6\\n", encoding="utf-8")
            diff = (
                "--- a/f.txt\\n+++ b/f.txt\\n"
                "@@ -1,2 +1,4 @@\\n"
                " L1\\n+A\\n+B\\n L2\\n"
                "@@ -5,2 +7,2 @@\\n"
                " L5\\n-L6\\n+L6_MOD\\n"
            )
            apply_patch_set(Path(d), diff)
            self.assertEqual(
                p.read_text(encoding="utf-8"),
                "L1\\nA\\nB\\nL2\\nL3\\nL4\\nL5\\nL6_MOD\\n",
            )

    def test_context_mismatch_raises_and_rolls_back_earlier_files(self):
        with tempfile.TemporaryDirectory() as d:
            p1 = Path(d) / "first.txt"
            p2 = Path(d) / "second.txt"
            p1.write_text("alpha\\nbeta\\n", encoding="utf-8")
            p2.write_text("foo\\nbar\\n", encoding="utf-8")
            diff = (
                "--- a/first.txt\\n+++ b/first.txt\\n"
                "@@ -1,2 +1,2 @@\\n alpha\\n-beta\\n+BETA\\n"
                "--- a/second.txt\\n+++ b/second.txt\\n"
                "@@ -1,2 +1,2 @@\\n WRONG_CONTEXT\\n-bar\\n+BAR\\n"
            )
            with self.assertRaises(PatchError):
                apply_patch_set(Path(d), diff)
            self.assertEqual(p1.read_text(encoding="utf-8"), "alpha\\nbeta\\n")
            self.assertEqual(p2.read_text(encoding="utf-8"), "foo\\nbar\\n")


if __name__ == "__main__":
    unittest.main()
''',
        },
        "ref_files": {
            "applier.py": '''\
from pathlib import Path
from typing import List

from diffparse import FilePatch, Hunk, PatchError, parse_unified_diff
from rollback import FileBackup


def apply_hunks_to_lines(lines: List[str], hunks: List[Hunk]) -> List[str]:
    result = list(lines)
    delta = 0
    for h in hunks:
        idx = max(0, h.old_start - 1 + delta)
        old_block: List[str] = []
        new_block: List[str] = []
        for entry in h.lines:
            tag, text = entry[0], entry[1:]
            if tag == " ":
                old_block.append(text)
                new_block.append(text)
            elif tag == "-":
                old_block.append(text)
            elif tag == "+":
                new_block.append(text)
        if result[idx : idx + len(old_block)] != old_block:
            raise PatchError(f"context mismatch at line {h.old_start}")
        result[idx : idx + len(old_block)] = new_block
        delta += len(new_block) - len(old_block)
    return result


def apply_patch_set(root: Path, diff_text: str) -> List[str]:
    patches: List[FilePatch] = parse_unified_diff(diff_text)
    backup = FileBackup()
    modified: List[str] = []
    try:
        for fp in patches:
            target = root / fp.new_path
            if not target.exists():
                raise PatchError(f"target missing: {fp.new_path}")
            backup.record(target)
            orig_text = target.read_text(encoding="utf-8")
            had_trailing_nl = orig_text.endswith("\\n")
            orig_lines = orig_text.splitlines()
            new_lines = apply_hunks_to_lines(orig_lines, fp.hunks)
            out = "\\n".join(new_lines) + ("\\n" if had_trailing_nl else "")
            target.write_text(out, encoding="utf-8")
            modified.append(fp.new_path)
    except Exception:
        backup.restore_all()
        raise
    return modified
''',
        },
    },
    # ------------------------------------------------------------------
    # 6. Multi-file 5-Field POSIX Cron Parser & Next-Fire Iterator
    # ------------------------------------------------------------------
    {
        "id": "deep_06_cron_sched",
        "prompt": (
            "Inspect this 5-field cron engine (`fields.py`, `matcher.py`, `schedule.py`, `tests/test_smoke.py`). "
            "Use `read` and surgical `edit` (avoid rewriting whole files with `write`) to fix all bugs so "
            "`python3 -m unittest discover -s tests` passes AND all POSIX cron invariants hold:\n"
            "1) `parse_field()` must support `*`, `*/step`, `a-b`, `a-b/step`, comma lists, and treat DOW `7` as Sunday (`0`).\n"
            "2) Standard POSIX cron DOM + DOW semantics: if BOTH day-of-month and day-of-week are restricted (neither is `*`), a date matches if EITHER DOM OR DOW matches; if only one is restricted, that one must match.\n"
            "3) `next_fire(expr, after)` must return the strictly next matching `datetime` (at least 1 minute after `after`, seconds=0) and handle month-ends / leap years (e.g. Feb 29) cleanly without crashing or skipping valid dates.\n"
            "Do not edit files under `tests/`. Verify with bash and reply DONE."
        ),
        "files": {
            "fields.py": '''\
from dataclasses import dataclass
from typing import Set


@dataclass(frozen=True)
class FieldSpec:
    values: Set[int]
    wildcard: bool


def parse_field(expr: str, lo: int, hi: int, allow_seven_as_zero: bool = False) -> FieldSpec:
    """Parse a single cron field into allowed integer values and wildcard flag."""
    raw = expr.strip()
    is_wild = (raw == "*")
    out: Set[int] = set()
    for part in raw.split(","):
        if "/" in part:
            base, step_s = part.split("/", 1)
            step = int(step_s)
            if step <= 0:
                raise ValueError(f"invalid step: {step}")
        else:
            base, step = part, 1

        if base == "*":
            start, end = lo, hi
        elif "-" in base:
            a, b = base.split("-", 1)
            start, end = int(a), int(b) - 1
        else:
            v = int(base)
            start, end = v, v

        for val in range(start, end + 1, step):
            if val < lo or val > hi:
                raise ValueError(f"value {val} out of bounds [{lo}, {hi}]")
            out.add(val)
    return FieldSpec(values=out, wildcard=is_wild)
''',
            "matcher.py": '''\
from dataclasses import dataclass
from datetime import datetime

from fields import FieldSpec, parse_field


@dataclass(frozen=True)
class CronExpr:
    minute: FieldSpec
    hour: FieldSpec
    dom: FieldSpec
    month: FieldSpec
    dow: FieldSpec  # 0=Sunday .. 6=Saturday


def parse_cron(expr: str) -> CronExpr:
    parts = expr.split()
    if len(parts) != 5:
        raise ValueError(f"expected 5 cron fields, got {len(parts)}")
    return CronExpr(
        minute=parse_field(parts[0], 0, 59),
        hour=parse_field(parts[1], 0, 23),
        dom=parse_field(parts[2], 1, 31),
        month=parse_field(parts[3], 1, 12),
        dow=parse_field(parts[4], 0, 6, allow_seven_as_zero=True),
    )


def py_weekday_to_cron_dow(dt: datetime) -> int:
    # Python Monday=0..Sunday=6 -> Cron Sunday=0, Monday=1..Saturday=6
    return (dt.weekday() + 1) % 7


def matches_datetime(cron: CronExpr, dt: datetime) -> bool:
    if dt.minute not in cron.minute.values:
        return False
    if dt.hour not in cron.hour.values:
        return False
    if dt.month not in cron.month.values:
        return False
    dom_ok = dt.day in cron.dom.values
    dow_ok = py_weekday_to_cron_dow(dt) in cron.dow.values
    return dom_ok and dow_ok
''',
            "schedule.py": '''\
from datetime import datetime, timedelta
from typing import List

from matcher import matches_datetime, parse_cron


def next_fire(expr: str, after: datetime) -> datetime:
    """Return the first datetime strictly after `after` matching `expr`."""
    cron = parse_cron(expr)
    cur = after.replace(second=0, microsecond=0)
    limit = cur + timedelta(days=366)
    while cur <= limit:
        if matches_datetime(cron, cur):
            return cur
        cur += timedelta(minutes=1)
    raise ValueError(f"no fire time found for {expr!r}")


def next_n_fires(expr: str, after: datetime, n: int) -> List[datetime]:
    out: List[datetime] = []
    cur = after
    for _ in range(n):
        cur = next_fire(expr, cur)
        out.append(cur)
    return out
''',
            "tests/test_smoke.py": '''\
import unittest
from datetime import datetime

from schedule import next_fire


class TestSmokeCron(unittest.TestCase):
    def test_every_15_min(self):
        dt = next_fire("*/15 * * * *", datetime(2026, 3, 1, 10, 5))
        self.assertEqual(dt, datetime(2026, 3, 1, 10, 15))


if __name__ == "__main__":
    unittest.main()
''',
        },
        "hidden_tests": {
            "tests/test_hidden_cron.py": '''\
import unittest
from datetime import datetime

from schedule import next_fire, next_n_fires


class TestHiddenCron(unittest.TestCase):
    def test_range_step_and_strict_after(self):
        # 10-20/3 -> 10, 13, 16, 19
        fires = next_n_fires("10-20/3 9 * * *", datetime(2026, 3, 1, 9, 10), 3)
        self.assertEqual(
            fires,
            [
                datetime(2026, 3, 1, 9, 13),
                datetime(2026, 3, 1, 9, 16),
                datetime(2026, 3, 1, 9, 19),
            ],
        )

    def test_dow_7_as_sunday_and_posix_dom_or_dow(self):
        # 2026-03-01 is Sunday (dow=0 / 7). 15th of month OR Sunday at 08:00.
        fires = next_n_fires("0 8 15 * 7", datetime(2026, 2, 28, 12, 0), 3)
        self.assertEqual(
            fires,
            [
                datetime(2026, 3, 1, 8, 0),   # Sunday
                datetime(2026, 3, 8, 8, 0),   # Sunday
                datetime(2026, 3, 15, 8, 0),  # 15th (also Sunday)
            ],
        )
        # 10th of March 2026 is Tuesday; 10th OR Wednesday (3) -> Mar 4 (Wed), Mar 10 (Tue), Mar 11 (Wed)
        fires2 = next_n_fires("0 9 10 * 3", datetime(2026, 3, 1, 0, 0), 3)
        self.assertEqual(
            fires2,
            [
                datetime(2026, 3, 4, 9, 0),
                datetime(2026, 3, 10, 9, 0),
                datetime(2026, 3, 11, 9, 0),
            ],
        )

    def test_leap_day(self):
        dt = next_fire("30 6 29 2 *", datetime(2025, 1, 1, 0, 0))
        self.assertEqual(dt, datetime(2028, 2, 29, 6, 30))


if __name__ == "__main__":
    unittest.main()
''',
        },
        "ref_files": {
            "fields.py": '''\
from dataclasses import dataclass
from typing import Set


@dataclass(frozen=True)
class FieldSpec:
    values: Set[int]
    wildcard: bool


def parse_field(expr: str, lo: int, hi: int, allow_seven_as_zero: bool = False) -> FieldSpec:
    raw = expr.strip()
    is_wild = (raw == "*")
    max_input = 7 if allow_seven_as_zero else hi
    out: Set[int] = set()
    for part in raw.split(","):
        if "/" in part:
            base, step_s = part.split("/", 1)
            step = int(step_s)
            if step <= 0:
                raise ValueError(f"invalid step: {step}")
        else:
            base, step = part, 1

        if base == "*":
            start, end = lo, hi
        elif "-" in base:
            a, b = base.split("-", 1)
            start, end = int(a), int(b)
        else:
            v = int(base)
            start, end = v, v

        if start < lo or end > max_input or start > end:
            raise ValueError(f"range {start}-{end} out of bounds [{lo}, {max_input}]")
        for val in range(start, end + 1, step):
            if allow_seven_as_zero and val == 7:
                val = 0
            if val < lo or val > hi:
                raise ValueError(f"value {val} out of bounds [{lo}, {hi}]")
            out.add(val)
    return FieldSpec(values=out, wildcard=is_wild)
''',
            "matcher.py": '''\
from dataclasses import dataclass
from datetime import datetime

from fields import FieldSpec, parse_field


@dataclass(frozen=True)
class CronExpr:
    minute: FieldSpec
    hour: FieldSpec
    dom: FieldSpec
    month: FieldSpec
    dow: FieldSpec


def parse_cron(expr: str) -> CronExpr:
    parts = expr.split()
    if len(parts) != 5:
        raise ValueError(f"expected 5 cron fields, got {len(parts)}")
    return CronExpr(
        minute=parse_field(parts[0], 0, 59),
        hour=parse_field(parts[1], 0, 23),
        dom=parse_field(parts[2], 1, 31),
        month=parse_field(parts[3], 1, 12),
        dow=parse_field(parts[4], 0, 6, allow_seven_as_zero=True),
    )


def py_weekday_to_cron_dow(dt: datetime) -> int:
    return (dt.weekday() + 1) % 7


def matches_datetime(cron: CronExpr, dt: datetime) -> bool:
    if dt.minute not in cron.minute.values:
        return False
    if dt.hour not in cron.hour.values:
        return False
    if dt.month not in cron.month.values:
        return False
    dom_ok = dt.day in cron.dom.values
    dow_ok = py_weekday_to_cron_dow(dt) in cron.dow.values
    if not cron.dom.wildcard and not cron.dow.wildcard:
        return dom_ok or dow_ok
    return dom_ok and dow_ok
''',
            "schedule.py": '''\
import calendar
from datetime import datetime, timedelta
from typing import List

from matcher import matches_datetime, parse_cron, py_weekday_to_cron_dow


def next_fire(expr: str, after: datetime) -> datetime:
    cron = parse_cron(expr)
    cur = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
    max_year = after.year + 8
    while cur.year <= max_year:
        if cur.month not in cron.month.values:
            ny = cur.year + (1 if cur.month == 12 else 0)
            nm = 1 if cur.month == 12 else cur.month + 1
            cur = datetime(ny, nm, 1, 0, 0)
            continue
        dom_ok = cur.day in cron.dom.values
        dow_ok = py_weekday_to_cron_dow(cur) in cron.dow.values
        day_ok = (dom_ok or dow_ok) if (not cron.dom.wildcard and not cron.dow.wildcard) else (dom_ok and dow_ok)
        if not day_ok:
            cur = datetime(cur.year, cur.month, cur.day, 0, 0) + timedelta(days=1)
            continue
        if cur.hour not in cron.hour.values:
            cur = datetime(cur.year, cur.month, cur.day, cur.hour, 0) + timedelta(hours=1)
            continue
        if matches_datetime(cron, cur):
            return cur
        cur += timedelta(minutes=1)
    raise ValueError(f"no fire time found for {expr!r}")


def next_n_fires(expr: str, after: datetime, n: int) -> List[datetime]:
    out: List[datetime] = []
    cur = after
    for _ in range(n):
        cur = next_fire(expr, cur)
        out.append(cur)
    return out
''',
        },
    },
    # ------------------------------------------------------------------
    # 7. Multi-file Transactional Lock Manager + Wait-For Deadlock Detection
    # ------------------------------------------------------------------
    {
        "id": "deep_07_lock_manager",
        "prompt": (
            "Inspect this deterministic lock manager (`waitgraph.py`, `rwlock.py`, `manager.py`, `tests/test_smoke.py`). "
            "Use `read` and surgical `edit` (avoid rewriting whole files with `write`) to fix all bugs so "
            "`python3 -m unittest discover -s tests` passes AND all concurrency invariants hold:\n"
            "1) `WaitForGraph.has_cycle()` must detect cycles of ANY length (including 3+ node cycles `T1->T2->T3->T1`), and `LockManager.acquire()` must raise `DeadlockError` (without leaving stale wait edges!) if queueing a waiter would create a cycle.\n"
            "2) Writer-preference fairness: once a writer is waiting on a resource, NEW readers (not already holding a shared lock on that resource) must queue behind the waiting writer rather than starving it.\n"
            "3) Lock upgrade: a transaction that is the SOLE holder of a shared (`S`) lock on a resource may immediately upgrade to exclusive (`X`). When a lock is released, waiting requests must be promoted in FIFO order (granting consecutive readers together, or a single writer when idle).\n"
            "Do not edit files under `tests/`. Verify with bash and reply DONE."
        ),
        "files": {
            "waitgraph.py": '''\
from collections import defaultdict
from typing import Dict, Set


class DeadlockError(RuntimeError):
    pass


class WaitForGraph:
    """Directed wait-for graph: edge u -> v means txn u is waiting on txn v."""

    def __init__(self) -> None:
        self._edges: Dict[str, Set[str]] = defaultdict(set)

    def add_wait(self, waiter: str, holders: Set[str]) -> None:
        for h in holders:
            if h != waiter:
                self._edges[waiter].add(h)

    def clear_waiter(self, waiter: str) -> None:
        self._edges.pop(waiter, None)

    def remove_txn(self, txn: str) -> None:
        self._edges.pop(txn, None)
        for s in self._edges.values():
            s.discard(txn)

    def has_cycle(self) -> bool:
        for u, nbrs in self._edges.items():
            for v in nbrs:
                if u in self._edges.get(v, ()):
                    return True
        return False
''',
            "rwlock.py": '''\
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Set, Tuple


@dataclass
class LockRequest:
    txn: str
    mode: str  # "S" or "X"


class ResourceLock:
    """Single-resource deterministic S/X lock state with wait queue."""

    def __init__(self, resource: str) -> None:
        self.resource = resource
        self.readers: Set[str] = set()
        self.writer: Optional[str] = None
        self.waiters: Deque[LockRequest] = deque()

    def holders(self) -> Set[str]:
        h = set(self.readers)
        if self.writer is not None:
            h.add(self.writer)
        return h

    def has_waiting_writer(self) -> bool:
        return any(req.mode == "X" for req in self.waiters)

    def can_grant_immediately(self, txn: str, mode: str) -> bool:
        if mode == "S":
            if self.writer == txn:
                return True
            if self.writer is not None:
                return False
            return True
        if mode == "X":
            if self.writer == txn:
                return True
            if self.writer is not None:
                return False
            return len(self.readers) == 0
        raise ValueError(f"invalid lock mode: {mode}")

    def grant(self, txn: str, mode: str) -> None:
        if mode == "S":
            if self.writer != txn:
                self.readers.add(txn)
        else:
            self.readers.discard(txn)
            self.writer = txn

    def release(self, txn: str) -> List[Tuple[str, str]]:
        self.readers.discard(txn)
        if self.writer == txn:
            self.writer = None
        self.waiters = deque(w for w in self.waiters if w.txn != txn)
        promoted: List[Tuple[str, str]] = []
        while self.waiters:
            nxt = self.waiters[0]
            if nxt.mode == "X":
                if self.writer is None and (not self.readers or self.readers == {nxt.txn}):
                    self.waiters.popleft()
                    self.grant(nxt.txn, "X")
                    promoted.append((nxt.txn, "X"))
                break
            else:
                if self.writer is None:
                    self.waiters.popleft()
                    self.grant(nxt.txn, "S")
                    promoted.append((nxt.txn, "S"))
                else:
                    break
        return promoted
''',
            "manager.py": '''\
from typing import Dict, List, Tuple

from rwlock import LockRequest, ResourceLock
from waitgraph import DeadlockError, WaitForGraph


class LockManager:
    """Multi-resource lock manager with deadlock detection."""

    def __init__(self) -> None:
        self.locks: Dict[str, ResourceLock] = {}
        self.graph = WaitForGraph()

    def _lock(self, resource: str) -> ResourceLock:
        if resource not in self.locks:
            self.locks[resource] = ResourceLock(resource)
        return self.locks[resource]

    def acquire(self, txn: str, resource: str, mode: str) -> bool:
        """Attempt to acquire lock. Returns True if granted, False if queued; raises DeadlockError on cycle."""
        lk = self._lock(resource)
        if lk.can_grant_immediately(txn, mode):
            lk.grant(txn, mode)
            return True
        holders = lk.holders() - {txn}
        self.graph.add_wait(txn, holders)
        if self.graph.has_cycle():
            raise DeadlockError(f"deadlock detected for {txn} on {resource}")
        lk.waiters.append(LockRequest(txn=txn, mode=mode))
        return False

    def release_all(self, txn: str) -> List[Tuple[str, str, str]]:
        """Release all locks held by `txn`; return list of (resource, promoted_txn, mode)."""
        self.graph.remove_txn(txn)
        promoted_all: List[Tuple[str, str, str]] = []
        for res, lk in self.locks.items():
            for p_txn, p_mode in lk.release(txn):
                self.graph.clear_waiter(p_txn)
                promoted_all.append((res, p_txn, p_mode))
        return promoted_all
''',
            "tests/test_smoke.py": '''\
import unittest

from manager import LockManager


class TestSmokeLocks(unittest.TestCase):
    def test_shared_and_release(self):
        lm = LockManager()
        self.assertTrue(lm.acquire("T1", "R1", "S"))
        self.assertTrue(lm.acquire("T2", "R1", "S"))
        self.assertFalse(lm.acquire("T3", "R1", "X"))
        lm.release_all("T1")
        promoted = lm.release_all("T2")
        self.assertEqual(promoted, [("R1", "T3", "X")])


if __name__ == "__main__":
    unittest.main()
''',
        },
        "hidden_tests": {
            "tests/test_hidden_locks.py": '''\
import unittest

from manager import LockManager
from waitgraph import DeadlockError


class TestHiddenLocks(unittest.TestCase):
    def test_three_node_deadlock_and_clean_recovery(self):
        lm = LockManager()
        self.assertTrue(lm.acquire("T1", "A", "X"))
        self.assertTrue(lm.acquire("T2", "B", "X"))
        self.assertTrue(lm.acquire("T3", "C", "X"))
        self.assertFalse(lm.acquire("T1", "B", "X"))  # T1 -> T2
        self.assertFalse(lm.acquire("T2", "C", "X"))  # T2 -> T3
        with self.assertRaises(DeadlockError):
            lm.acquire("T3", "A", "X")                # T3 -> T1 => 3-cycle!
        # Stale edge must have been cleaned up so T3 can still acquire an unrelated lock
        self.assertTrue(lm.acquire("T3", "D", "X"))

    def test_writer_preference_blocks_new_readers(self):
        lm = LockManager()
        self.assertTrue(lm.acquire("R1", "X", "S"))
        self.assertFalse(lm.acquire("W1", "X", "X"))   # writer queued
        self.assertFalse(lm.acquire("R2", "X", "S"))   # new reader MUST queue behind W1
        promoted = lm.release_all("R1")
        self.assertEqual(promoted, [("X", "W1", "X")])
        promoted2 = lm.release_all("W1")
        self.assertEqual(promoted2, [("X", "R2", "S")])

    def test_sole_reader_upgrade(self):
        lm = LockManager()
        self.assertTrue(lm.acquire("T1", "K", "S"))
        self.assertTrue(lm.acquire("T1", "K", "X"))
        self.assertFalse(lm.acquire("T2", "K", "S"))


if __name__ == "__main__":
    unittest.main()
''',
        },
        "ref_files": {
            "waitgraph.py": '''\
from collections import defaultdict
from typing import Dict, Set


class DeadlockError(RuntimeError):
    pass


class WaitForGraph:
    def __init__(self) -> None:
        self._edges: Dict[str, Set[str]] = defaultdict(set)

    def add_wait(self, waiter: str, holders: Set[str]) -> None:
        for h in holders:
            if h != waiter:
                self._edges[waiter].add(h)

    def clear_waiter(self, waiter: str) -> None:
        self._edges.pop(waiter, None)

    def remove_txn(self, txn: str) -> None:
        self._edges.pop(txn, None)
        for s in self._edges.values():
            s.discard(txn)

    def has_cycle(self) -> bool:
        visiting: Set[str] = set()
        visited: Set[str] = set()

        def dfs(u: str) -> bool:
            if u in visiting:
                return True
            if u in visited:
                return False
            visiting.add(u)
            for v in self._edges.get(u, ()):
                if dfs(v):
                    return True
            visiting.remove(u)
            visited.add(u)
            return False

        for node in list(self._edges.keys()):
            if node not in visited and dfs(node):
                return True
        return False
''',
            "rwlock.py": '''\
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Set, Tuple


@dataclass
class LockRequest:
    txn: str
    mode: str


class ResourceLock:
    def __init__(self, resource: str) -> None:
        self.resource = resource
        self.readers: Set[str] = set()
        self.writer: Optional[str] = None
        self.waiters: Deque[LockRequest] = deque()

    def holders(self) -> Set[str]:
        h = set(self.readers)
        if self.writer is not None:
            h.add(self.writer)
        return h

    def has_waiting_writer(self) -> bool:
        return any(req.mode == "X" for req in self.waiters)

    def can_grant_immediately(self, txn: str, mode: str) -> bool:
        if mode == "S":
            if self.writer == txn or txn in self.readers:
                return True
            if self.writer is not None or self.has_waiting_writer():
                return False
            return True
        if mode == "X":
            if self.writer == txn:
                return True
            if self.writer is not None:
                return False
            return len(self.readers) == 0 or self.readers == {txn}
        raise ValueError(f"invalid lock mode: {mode}")

    def grant(self, txn: str, mode: str) -> None:
        if mode == "S":
            if self.writer != txn:
                self.readers.add(txn)
        else:
            self.readers.discard(txn)
            self.writer = txn

    def release(self, txn: str) -> List[Tuple[str, str]]:
        self.readers.discard(txn)
        if self.writer == txn:
            self.writer = None
        self.waiters = deque(w for w in self.waiters if w.txn != txn)
        promoted: List[Tuple[str, str]] = []
        while self.waiters:
            nxt = self.waiters[0]
            if nxt.mode == "X":
                if self.writer is None and (not self.readers or self.readers == {nxt.txn}):
                    self.waiters.popleft()
                    self.grant(nxt.txn, "X")
                    promoted.append((nxt.txn, "X"))
                break
            else:
                if self.writer is None:
                    self.waiters.popleft()
                    self.grant(nxt.txn, "S")
                    promoted.append((nxt.txn, "S"))
                else:
                    break
        return promoted
''',
            "manager.py": '''\
from typing import Dict, List, Tuple

from rwlock import LockRequest, ResourceLock
from waitgraph import DeadlockError, WaitForGraph


class LockManager:
    def __init__(self) -> None:
        self.locks: Dict[str, ResourceLock] = {}
        self.graph = WaitForGraph()

    def _lock(self, resource: str) -> ResourceLock:
        if resource not in self.locks:
            self.locks[resource] = ResourceLock(resource)
        return self.locks[resource]

    def acquire(self, txn: str, resource: str, mode: str) -> bool:
        lk = self._lock(resource)
        if lk.can_grant_immediately(txn, mode):
            lk.grant(txn, mode)
            return True
        holders = lk.holders() - {txn}
        prev = set(self.graph._edges.get(txn, ()))
        self.graph.add_wait(txn, holders)
        if self.graph.has_cycle():
            if prev:
                self.graph._edges[txn] = prev
            else:
                self.graph.clear_waiter(txn)
            raise DeadlockError(f"deadlock detected for {txn} on {resource}")
        lk.waiters.append(LockRequest(txn=txn, mode=mode))
        return False

    def release_all(self, txn: str) -> List[Tuple[str, str, str]]:
        self.graph.remove_txn(txn)
        promoted_all: List[Tuple[str, str, str]] = []
        for res, lk in self.locks.items():
            for p_txn, p_mode in lk.release(txn):
                self.graph.clear_waiter(p_txn)
                promoted_all.append((res, p_txn, p_mode))
        return promoted_all
''',
        },
    },
    # ------------------------------------------------------------------
    # 8. Multi-file Mini Template Engine (Tokenizer + Parser + Scoped Renderer)
    # ------------------------------------------------------------------
    {
        "id": "deep_08_template_engine",
        "prompt": (
            "Inspect this mini template engine (`tokenizer.py`, `parser.py`, `renderer.py`, `tests/test_smoke.py`). "
            "Use `read` and surgical `edit` (avoid rewriting whole files with `write`) to fix all bugs so "
            "`python3 -m unittest discover -s tests` passes AND all rendering invariants hold:\n"
            "1) Nested `{% if ... %}...{% else %}...{% endif %}` and `{% for x in seq %}...{% endfor %}` blocks must parse cleanly with proper block-stack matching (never mis-closing an outer block on an inner `endif`/`endfor`).\n"
            "2) `{{ expr }}` must HTML-escape `&`, `<`, `>`, `\"`, and `'` by default; `{{ expr | safe }}` must render raw without escaping; `{{ expr | upper }}` must uppercase then still HTML-escape.\n"
            "3) `{% for item in items %}` must use a child scope so the loop variable does NOT leak into or overwrite an outer variable of the same name after the loop finishes.\n"
            "Do not edit files under `tests/`. Verify with bash and reply DONE."
        ),
        "files": {
            "tokenizer.py": '''\
import re
from dataclasses import dataclass
from typing import List

TOKEN_RE = re.compile(r"(\\{\\{.*?\\}\\}|\\{%.*?%\\})", re.DOTALL)


@dataclass
class Token:
    kind: str   # "TEXT", "VAR", "TAG"
    value: str


def tokenize(template: str) -> List[Token]:
    tokens: List[Token] = []
    for part in TOKEN_RE.split(template):
        if not part:
            continue
        if part.startswith("{{") and part.endswith("}}"):
            tokens.append(Token("VAR", part[2:-2].strip()))
        elif part.startswith("{%") and part.endswith("%}"):
            tokens.append(Token("TAG", part[2:-2].strip()))
        else:
            tokens.append(Token("TEXT", part))
    return tokens
''',
            "parser.py": '''\
from dataclasses import dataclass, field
from typing import List, Tuple

from tokenizer import Token


class TemplateSyntaxError(ValueError):
    pass


@dataclass
class TextNode:
    text: str


@dataclass
class VarNode:
    expr: str
    filters: List[str] = field(default_factory=list)


@dataclass
class IfNode:
    cond: str
    then_body: List[object] = field(default_factory=list)
    else_body: List[object] = field(default_factory=list)


@dataclass
class ForNode:
    var_name: str
    iter_expr: str
    body: List[object] = field(default_factory=list)


def _parse_block(tokens: List[Token], idx: int, stop_tags: Tuple[str, ...]) -> Tuple[List[object], int, str]:
    nodes: List[object] = []
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.kind == "TEXT":
            nodes.append(TextNode(tok.value))
            idx += 1
        elif tok.kind == "VAR":
            parts = [p.strip() for p in tok.value.split("|")]
            nodes.append(VarNode(expr=parts[0], filters=parts[1:]))
            idx += 1
        elif tok.kind == "TAG":
            tag = tok.value
            if tag in stop_tags:
                return nodes, idx + 1, tag
            if tag.startswith("if "):
                cond = tag[3:].strip()
                then_body, idx, end_tag = _parse_block(tokens, idx + 1, ("endif",))
                nodes.append(IfNode(cond=cond, then_body=then_body, else_body=[]))
            elif tag.startswith("for "):
                rest = tag[4:].strip()
                var_name, iter_expr = [x.strip() for x in rest.split(" in ", 1)]
                body, idx, end_tag = _parse_block(tokens, idx + 1, ("endfor",))
                nodes.append(ForNode(var_name=var_name, iter_expr=iter_expr, body=body))
            else:
                raise TemplateSyntaxError(f"unexpected tag: {tag}")
    if stop_tags:
        raise TemplateSyntaxError(f"unclosed block, expected one of {stop_tags}")
    return nodes, idx, ""


def parse_tokens(tokens: List[Token]) -> List[object]:
    nodes, _, _ = _parse_block(tokens, 0, ())
    return nodes
''',
            "renderer.py": '''\
from typing import Any, Dict, List

from parser import ForNode, IfNode, TextNode, VarNode, parse_tokens
from tokenizer import tokenize


def _escape_html(s: str) -> str:
    return s.replace("<", "&lt;").replace(">", "&gt;").replace("&", "&amp;")


def _resolve(ctx: Dict[str, Any], expr: str) -> Any:
    cur: Any = ctx
    for part in expr.split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            cur = getattr(cur, part, None)
    return cur


def _render_nodes(nodes: List[object], ctx: Dict[str, Any]) -> str:
    out: List[str] = []
    for n in nodes:
        if isinstance(n, TextNode):
            out.append(n.text)
        elif isinstance(n, VarNode):
            val = _resolve(ctx, n.expr)
            s = "" if val is None else str(val)
            is_safe = False
            for flt in n.filters:
                if flt == "upper":
                    s = s.upper()
                elif flt == "lower":
                    s = s.lower()
                elif flt == "safe":
                    is_safe = True
            out.append(_escape_html(s))
        elif isinstance(n, IfNode):
            branch = n.then_body if _resolve(ctx, n.cond) else n.else_body
            out.append(_render_nodes(branch, ctx))
        elif isinstance(n, ForNode):
            seq = _resolve(ctx, n.iter_expr) or []
            for item in seq:
                ctx[n.var_name] = item
                out.append(_render_nodes(n.body, ctx))
    return "".join(out)


def render(template: str, context: Dict[str, Any]) -> str:
    nodes = parse_tokens(tokenize(template))
    return _render_nodes(nodes, dict(context))
''',
            "tests/test_smoke.py": '''\
import unittest

from renderer import render


class TestSmokeTemplate(unittest.TestCase):
    def test_var_and_loop(self):
        tpl = "Hello {{ name }}: {% for x in nums %}{{ x }},{% endfor %}"
        self.assertEqual(render(tpl, {"name": "World", "nums": [1, 2, 3]}), "Hello World: 1,2,3,")


if __name__ == "__main__":
    unittest.main()
''',
        },
        "hidden_tests": {
            "tests/test_hidden_tpl.py": '''\
import unittest

from renderer import render


class TestHiddenTemplate(unittest.TestCase):
    def test_nested_if_else_inside_for(self):
        tpl = (
            "{% for u in users %}"
            "{% if u.admin %}[A:{{ u.name | upper }}]"
            "{% else %}[U:{{ u.name }}]{% endif %}"
            "{% endfor %}"
        )
        ctx = {
            "users": [
                {"name": "Ada", "admin": True},
                {"name": "Bob", "admin": False},
            ]
        }
        self.assertEqual(render(tpl, ctx), "[A:ADA][U:Bob]")

    def test_html_escape_and_safe_filter(self):
        tpl = "{{ raw }}|{{ raw | safe }}|{{ tag | upper }}"
        res = render(tpl, {"raw": "<b title=\\"x\\">'&'</b>", "tag": "<a&b>"})
        self.assertEqual(
            res,
            "&lt;b title=&quot;x&quot;&gt;&#x27;&amp;&#x27;&lt;/b&gt;|<b title=\\"x\\">'&'</b>|&lt;A&amp;B&gt;",
        )

    def test_loop_var_does_not_overwrite_outer_scope(self):
        tpl = "{{ x }}-{% for x in items %}{{ x }}{% endfor %}-{{ x }}"
        self.assertEqual(render(tpl, {"x": "OUTER", "items": ["1", "2"]}), "OUTER-12-OUTER")


if __name__ == "__main__":
    unittest.main()
''',
        },
        "ref_files": {
            "parser.py": '''\
from dataclasses import dataclass, field
from typing import List, Tuple

from tokenizer import Token


class TemplateSyntaxError(ValueError):
    pass


@dataclass
class TextNode:
    text: str


@dataclass
class VarNode:
    expr: str
    filters: List[str] = field(default_factory=list)


@dataclass
class IfNode:
    cond: str
    then_body: List[object] = field(default_factory=list)
    else_body: List[object] = field(default_factory=list)


@dataclass
class ForNode:
    var_name: str
    iter_expr: str
    body: List[object] = field(default_factory=list)


def _parse_block(tokens: List[Token], idx: int, stop_tags: Tuple[str, ...]) -> Tuple[List[object], int, str]:
    nodes: List[object] = []
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.kind == "TEXT":
            nodes.append(TextNode(tok.value))
            idx += 1
        elif tok.kind == "VAR":
            parts = [p.strip() for p in tok.value.split("|")]
            nodes.append(VarNode(expr=parts[0], filters=parts[1:]))
            idx += 1
        elif tok.kind == "TAG":
            tag = tok.value
            if tag in stop_tags:
                return nodes, idx + 1, tag
            if tag.startswith("if "):
                cond = tag[3:].strip()
                then_body, idx, end_tag = _parse_block(tokens, idx + 1, ("else", "endif"))
                else_body: List[object] = []
                if end_tag == "else":
                    else_body, idx, end_tag = _parse_block(tokens, idx, ("endif",))
                nodes.append(IfNode(cond=cond, then_body=then_body, else_body=else_body))
            elif tag.startswith("for "):
                rest = tag[4:].strip()
                var_name, iter_expr = [x.strip() for x in rest.split(" in ", 1)]
                body, idx, end_tag = _parse_block(tokens, idx + 1, ("endfor",))
                nodes.append(ForNode(var_name=var_name, iter_expr=iter_expr, body=body))
            else:
                raise TemplateSyntaxError(f"unexpected tag: {tag}")
    if stop_tags:
        raise TemplateSyntaxError(f"unclosed block, expected one of {stop_tags}")
    return nodes, idx, ""


def parse_tokens(tokens: List[Token]) -> List[object]:
    nodes, _, _ = _parse_block(tokens, 0, ())
    return nodes
''',
            "renderer.py": '''\
import html
from typing import Any, Dict, List

from parser import ForNode, IfNode, TextNode, VarNode, parse_tokens
from tokenizer import tokenize


def _escape_html(s: str) -> str:
    return html.escape(s, quote=True)


def _resolve(ctx: Dict[str, Any], expr: str) -> Any:
    cur: Any = ctx
    for part in expr.split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            cur = getattr(cur, part, None)
    return cur


def _render_nodes(nodes: List[object], ctx: Dict[str, Any]) -> str:
    out: List[str] = []
    for n in nodes:
        if isinstance(n, TextNode):
            out.append(n.text)
        elif isinstance(n, VarNode):
            val = _resolve(ctx, n.expr)
            s = "" if val is None else str(val)
            is_safe = False
            for flt in n.filters:
                if flt == "upper":
                    s = s.upper()
                elif flt == "lower":
                    s = s.lower()
                elif flt == "safe":
                    is_safe = True
            out.append(s if is_safe else _escape_html(s))
        elif isinstance(n, IfNode):
            branch = n.then_body if _resolve(ctx, n.cond) else n.else_body
            out.append(_render_nodes(branch, ctx))
        elif isinstance(n, ForNode):
            seq = _resolve(ctx, n.iter_expr) or []
            for item in seq:
                child = dict(ctx)
                child[n.var_name] = item
                out.append(_render_nodes(n.body, child))
    return "".join(out)


def render(template: str, context: Dict[str, Any]) -> str:
    nodes = parse_tokens(tokenize(template))
    return _render_nodes(nodes, dict(context))
''',
        },
    },
]
