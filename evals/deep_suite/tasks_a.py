"""Tasks 1-4 of the unseen multi-file surgical-edit pi benchmark suite.

Each task is a self-contained multi-file Python mini-repo (~200-350 LOC) with:
- `files`: initial repo files including public `tests/test_smoke.py`
- `hidden_tests`: dict of hidden unittest files injected ONLY after agent finishes
- `ref_files`: reference fixed files used solely by `--self-check` (never exposed to agent)
"""

TASKS_A = [
    # ------------------------------------------------------------------
    # 1. Multi-file WAL + Segmented KV Store + Compactor
    # ------------------------------------------------------------------
    {
        "id": "deep_01_kv_wal",
        "prompt": (
            "Inspect this multi-file KV store (`wal.py`, `store.py`, `compactor.py`, `tests/test_smoke.py`). "
            "Use `read` and surgical `edit` (avoid rewriting whole files with `write`) to fix all bugs so "
            "`python3 -m unittest discover -s tests` passes AND all durability/compaction/snapshot invariants hold:\n"
            "1) WAL recovery must tolerate a partial/corrupt trailing record by truncating cleanly at the last valid record boundary (never dropping earlier valid records or crashing).\n"
            "2) Compaction across ordered segments [oldest..newest] must preserve tombstones if older uncompacted segments exist or properly drop deleted keys without resurrecting stale values from older segments.\n"
            "3) `store.snapshot()` must return an isolated point-in-time dict that is not affected by later `put`/`delete` calls, and `get()`/`keys()` must reflect deletions.\n"
            "Do not edit files under `tests/`. Verify with bash and reply DONE."
        ),
        "files": {
            "wal.py": '''\
import json
import struct
import zlib
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

MAGIC = b"WL01"
HEADER_FMT = ">4sII"  # magic, payload_len, crc32
HEADER_SIZE = struct.calcsize(HEADER_FMT)


class WALError(Exception):
    pass


class WriteAheadLog:
    """Append-only length-prefixed CRC32-protected write-ahead log."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_bytes(b"")

    def append(self, op: str, key: str, value: Optional[str] = None) -> int:
        record = {"op": op, "key": key, "value": value}
        payload = json.dumps(record, separators=(",", ":")).encode("utf-8")
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        frame = struct.pack(HEADER_FMT, MAGIC, len(payload), crc) + payload
        with self.path.open("ab") as f:
            pos = f.tell()
            f.write(frame)
            f.flush()
        return pos

    def iter_records(self) -> Iterator[Tuple[str, str, Optional[str]]]:
        """Yield (op, key, value) for all valid records in order."""
        raw = self.path.read_bytes()
        offset = 0
        total = len(raw)
        while offset < total:
            magic, length, expected_crc = struct.unpack_from(HEADER_FMT, raw, offset)
            if magic != MAGIC:
                raise WALError(f"bad magic at {offset}")
            start = offset + HEADER_SIZE
            end = start + length
            payload = raw[start:end]
            if len(payload) < length:
                raise WALError(f"truncated payload at {offset}")
            actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
            if actual_crc != expected_crc:
                raise WALError(f"crc mismatch at {offset}")
            obj = json.loads(payload.decode("utf-8"))
            yield obj["op"], obj["key"], obj.get("value")
            offset = end

    def read_all(self) -> List[Tuple[str, str, Optional[str]]]:
        return list(self.iter_records())

    def reset(self) -> None:
        self.path.write_bytes(b"")

    def size_bytes(self) -> int:
        return self.path.stat().st_size if self.path.exists() else 0
''',
            "compactor.py": '''\
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TOMBSTONE = "__TOMBSTONE__"


def write_segment(path: Path, entries: Dict[str, Optional[str]]) -> Path:
    """Persist a segment map where None represents a deletion tombstone."""
    encoded = {k: (TOMBSTONE if v is None else v) for k, v in sorted(entries.items())}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(encoded, indent=2) + "\\n", encoding="utf-8")
    tmp.replace(path)
    return path


def read_segment(path: Path) -> Dict[str, Optional[str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: (None if v == TOMBSTONE else v) for k, v in raw.items()}


def compact_segments(
    segments: List[Path],
    dest: Path,
    drop_tombstones: bool = True,
) -> Tuple[Path, Dict[str, Optional[str]]]:
    """Merge ordered segment files [oldest .. newest] into `dest`.

    If `drop_tombstones` is True (full compaction covering the oldest segment),
    keys whose final state is deleted may be omitted from `dest`.
    If `drop_tombstones` is False (partial compaction of newer segments only),
    tombstones MUST be retained so older uncompacted segments cannot resurrect keys.
    """
    merged: Dict[str, Optional[str]] = {}
    for seg_path in reversed(segments):
        data = read_segment(seg_path)
        for k, v in data.items():
            if v is None:
                merged.pop(k, None)
            else:
                merged[k] = v
    write_segment(dest, merged)
    return dest, merged
''',
            "store.py": '''\
from pathlib import Path
from typing import Dict, List, Optional

from compactor import compact_segments, read_segment, write_segment
from wal import WriteAheadLog


class SegmentedKVStore:
    """Disk-backed KV store with immutable segments + active WAL."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.seg_dir = self.root / "segments"
        self.seg_dir.mkdir(parents=True, exist_ok=True)
        self.wal = WriteAheadLog(self.root / "active.wal")
        self._mem: Dict[str, Optional[str]] = {}
        self._live_view: Dict[str, str] = {}
        self._load()

    def _segment_paths(self) -> List[Path]:
        return sorted(self.seg_dir.glob("seg_*.json"))

    def _next_segment_path(self) -> Path:
        existing = self._segment_paths()
        if not existing:
            return self.seg_dir / "seg_0001.json"
        last_num = int(existing[-1].stem.split("_")[1])
        return self.seg_dir / f"seg_{last_num + 1:04d}.json"

    def _rebuild_live_view(self) -> None:
        self._live_view.clear()
        for seg in self._segment_paths():
            for k, v in read_segment(seg).items():
                if v is None:
                    self._live_view.pop(k, None)
                else:
                    self._live_view[k] = v
        for k, v in self._mem.items():
            if v is None:
                self._live_view.pop(k, None)
            else:
                self._live_view[k] = v

    def _load(self) -> None:
        self._mem.clear()
        for op, key, value in self.wal.read_all():
            if op == "put":
                self._mem[key] = value
            elif op == "del":
                self._mem[key] = None
        self._rebuild_live_view()

    def put(self, key: str, value: str) -> None:
        self.wal.append("put", key, value)
        self._mem[key] = value
        self._live_view[key] = value

    def delete(self, key: str) -> None:
        self.wal.append("del", key, None)
        self._mem[key] = None
        self._live_view.pop(key, None)

    def get(self, key: str) -> Optional[str]:
        return self._live_view.get(key)

    def keys(self) -> List[str]:
        return sorted(self._live_view.keys())

    def snapshot(self) -> Dict[str, str]:
        return self._live_view

    def flush(self) -> Optional[Path]:
        if not self._mem:
            return None
        seg_path = write_segment(self._next_segment_path(), self._mem)
        self._mem.clear()
        self.wal.reset()
        self._rebuild_live_view()
        return seg_path

    def compact(self, keep_oldest: int = 0) -> None:
        segs = self._segment_paths()
        if len(segs) <= keep_oldest + 1:
            return
        targets = segs[keep_oldest:]
        drop_tombstones = (keep_oldest == 0)
        out_path = self.seg_dir / "seg_compact_tmp.json"
        compact_segments(targets, out_path, drop_tombstones=drop_tombstones)
        first = targets[0]
        for p in targets:
            p.unlink()
        out_path.replace(first)
        self._rebuild_live_view()
''',
            "tests/test_smoke.py": '''\
import tempfile
import unittest
from pathlib import Path

from store import SegmentedKVStore


class TestSmokeKV(unittest.TestCase):
    def test_put_flush_and_reopen(self):
        with tempfile.TemporaryDirectory() as d:
            s = SegmentedKVStore(Path(d))
            s.put("a", "1")
            s.put("b", "2")
            s.flush()
            s.put("a", "10")
            s.delete("b")
            s.flush()
            s.compact()
            s2 = SegmentedKVStore(Path(d))
            self.assertEqual(s2.get("a"), "10")
            self.assertIsNone(s2.get("b"))


if __name__ == "__main__":
    unittest.main()
''',
        },
        "hidden_tests": {
            "tests/test_hidden_kv.py": '''\
import tempfile
import unittest
from pathlib import Path

from store import SegmentedKVStore


class TestHiddenKV(unittest.TestCase):
    def test_torn_wal_truncation_and_continuation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            s = SegmentedKVStore(root)
            s.put("k1", "v1")
            s.put("k2", "v2")
            # Append partial/corrupt trailing bytes simulating crash mid-write
            with (root / "active.wal").open("ab") as f:
                f.write(b"WL01\\x00\\x00\\x00\\x50\\x12\\x34")
            s2 = SegmentedKVStore(root)
            self.assertEqual(s2.get("k1"), "v1")
            self.assertEqual(s2.get("k2"), "v2")
            # Appending after recovery must remain readable on next reopen
            s2.put("k3", "v3")
            s3 = SegmentedKVStore(root)
            self.assertEqual(s3.get("k3"), "v3")
            self.assertEqual(s3.keys(), ["k1", "k2", "k3"])

    def test_corrupt_crc_trailing_frame(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            s = SegmentedKVStore(root)
            s.put("a", "good")
            s.put("b", "will_corrupt")
            raw = bytearray((root / "active.wal").read_bytes())
            raw[-1] ^= 0xFF
            (root / "active.wal").write_bytes(bytes(raw))
            s2 = SegmentedKVStore(root)
            self.assertEqual(s2.get("a"), "good")
            self.assertIsNone(s2.get("b"))

    def test_partial_compaction_preserves_tombstones(self):
        with tempfile.TemporaryDirectory() as d:
            s = SegmentedKVStore(Path(d))
            s.put("x", "old")
            s.put("y", "keep")
            s.flush()  # seg_0001
            s.put("x", "mid")
            s.flush()  # seg_0002
            s.delete("x")
            s.flush()  # seg_0003
            # Partial compaction keeping seg_0001 uncompacted MUST retain tombstone for x!
            s.compact(keep_oldest=1)
            self.assertIsNone(s.get("x"))
            self.assertEqual(s.get("y"), "keep")
            s2 = SegmentedKVStore(Path(d))
            self.assertIsNone(s2.get("x"))
            self.assertEqual(s2.get("y"), "keep")

    def test_snapshot_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            s = SegmentedKVStore(Path(d))
            s.put("a", "1")
            snap = s.snapshot()
            s.put("a", "2")
            s.put("b", "3")
            s.delete("a")
            self.assertEqual(snap, {"a": "1"})


if __name__ == "__main__":
    unittest.main()
''',
        },
        "ref_files": {
            "wal.py": '''\
import json
import struct
import zlib
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

MAGIC = b"WL01"
HEADER_FMT = ">4sII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)


class WALError(Exception):
    pass


class WriteAheadLog:
    """Append-only length-prefixed CRC32-protected write-ahead log."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_bytes(b"")

    def append(self, op: str, key: str, value: Optional[str] = None) -> int:
        record = {"op": op, "key": key, "value": value}
        payload = json.dumps(record, separators=(",", ":")).encode("utf-8")
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        frame = struct.pack(HEADER_FMT, MAGIC, len(payload), crc) + payload
        with self.path.open("ab") as f:
            pos = f.tell()
            f.write(frame)
            f.flush()
        return pos

    def iter_records(self) -> Iterator[Tuple[str, str, Optional[str]]]:
        raw = self.path.read_bytes()
        offset = 0
        total = len(raw)
        valid_end = 0
        while offset < total:
            if total - offset < HEADER_SIZE:
                break
            magic, length, expected_crc = struct.unpack_from(HEADER_FMT, raw, offset)
            if magic != MAGIC:
                break
            start = offset + HEADER_SIZE
            end = start + length
            if end > total:
                break
            payload = raw[start:end]
            actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
            if actual_crc != expected_crc:
                break
            try:
                obj = json.loads(payload.decode("utf-8"))
            except Exception:
                break
            valid_end = end
            offset = end
            yield obj["op"], obj["key"], obj.get("value")
        if valid_end < total:
            with self.path.open("r+b") as f:
                f.truncate(valid_end)

    def read_all(self) -> List[Tuple[str, str, Optional[str]]]:
        return list(self.iter_records())

    def reset(self) -> None:
        self.path.write_bytes(b"")

    def size_bytes(self) -> int:
        return self.path.stat().st_size if self.path.exists() else 0
''',
            "compactor.py": '''\
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TOMBSTONE = "__TOMBSTONE__"


def write_segment(path: Path, entries: Dict[str, Optional[str]]) -> Path:
    encoded = {k: (TOMBSTONE if v is None else v) for k, v in sorted(entries.items())}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(encoded, indent=2) + "\\n", encoding="utf-8")
    tmp.replace(path)
    return path


def read_segment(path: Path) -> Dict[str, Optional[str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: (None if v == TOMBSTONE else v) for k, v in raw.items()}


def compact_segments(
    segments: List[Path],
    dest: Path,
    drop_tombstones: bool = True,
) -> Tuple[Path, Dict[str, Optional[str]]]:
    merged: Dict[str, Optional[str]] = {}
    for seg_path in segments:
        data = read_segment(seg_path)
        for k, v in data.items():
            merged[k] = v
    if drop_tombstones:
        merged = {k: v for k, v in merged.items() if v is not None}
    write_segment(dest, merged)
    return dest, merged
''',
            "store.py": '''\
from pathlib import Path
from typing import Dict, List, Optional

from compactor import compact_segments, read_segment, write_segment
from wal import WriteAheadLog


class SegmentedKVStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.seg_dir = self.root / "segments"
        self.seg_dir.mkdir(parents=True, exist_ok=True)
        self.wal = WriteAheadLog(self.root / "active.wal")
        self._mem: Dict[str, Optional[str]] = {}
        self._live_view: Dict[str, str] = {}
        self._load()

    def _segment_paths(self) -> List[Path]:
        return sorted(self.seg_dir.glob("seg_*.json"))

    def _next_segment_path(self) -> Path:
        existing = self._segment_paths()
        if not existing:
            return self.seg_dir / "seg_0001.json"
        last_num = int(existing[-1].stem.split("_")[1])
        return self.seg_dir / f"seg_{last_num + 1:04d}.json"

    def _rebuild_live_view(self) -> None:
        self._live_view.clear()
        for seg in self._segment_paths():
            for k, v in read_segment(seg).items():
                if v is None:
                    self._live_view.pop(k, None)
                else:
                    self._live_view[k] = v
        for k, v in self._mem.items():
            if v is None:
                self._live_view.pop(k, None)
            else:
                self._live_view[k] = v

    def _load(self) -> None:
        self._mem.clear()
        for op, key, value in self.wal.read_all():
            if op == "put":
                self._mem[key] = value
            elif op == "del":
                self._mem[key] = None
        self._rebuild_live_view()

    def put(self, key: str, value: str) -> None:
        self.wal.append("put", key, value)
        self._mem[key] = value
        self._live_view[key] = value

    def delete(self, key: str) -> None:
        self.wal.append("del", key, None)
        self._mem[key] = None
        self._live_view.pop(key, None)

    def get(self, key: str) -> Optional[str]:
        return self._live_view.get(key)

    def keys(self) -> List[str]:
        return sorted(self._live_view.keys())

    def snapshot(self) -> Dict[str, str]:
        return dict(self._live_view)

    def flush(self) -> Optional[Path]:
        if not self._mem:
            return None
        seg_path = write_segment(self._next_segment_path(), self._mem)
        self._mem.clear()
        self.wal.reset()
        self._rebuild_live_view()
        return seg_path

    def compact(self, keep_oldest: int = 0) -> None:
        segs = self._segment_paths()
        if len(segs) <= keep_oldest + 1:
            return
        targets = segs[keep_oldest:]
        drop_tombstones = (keep_oldest == 0)
        out_path = self.seg_dir / "seg_compact_tmp.json"
        compact_segments(targets, out_path, drop_tombstones=drop_tombstones)
        first = targets[0]
        for p in targets:
            p.unlink()
        out_path.replace(first)
        self._rebuild_live_view()
''',
        },
    },
    # ------------------------------------------------------------------
    # 2. Multi-file Task DAG Scheduler with Quotas & Retries
    # ------------------------------------------------------------------
    {
        "id": "deep_02_scheduler_dag",
        "prompt": (
            "Inspect this task DAG scheduler (`models.py`, `graph.py`, `scheduler.py`, `tests/test_smoke.py`). "
            "Use `read` and surgical `edit` (do not rewrite entire files with `write`) to fix all bugs so "
            "`python3 -m unittest discover -s tests` passes AND all scheduling invariants hold:\n"
            "1) `validate_dag()` must reject cycles in ANY connected component (not just those reachable from root nodes) and reject unknown dependency IDs.\n"
            "2) When a running task fails and has retries remaining, its resource slots must be released before re-queueing so other tasks / retries never deadlock.\n"
            "3) When a task exhausts all retries and ends in `FAILED`, all transitive downstream dependents must be marked `BLOCKED` and never dispatched.\n"
            "4) Among ready tasks that fit available slots, higher `priority` (lower integer = higher priority, ties broken by `task_id`) must dispatch first.\n"
            "Do not edit files under `tests/`. Verify with bash and reply DONE."
        ),
        "files": {
            "models.py": '''\
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Set


class TaskState(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"


@dataclass
class TaskSpec:
    task_id: str
    deps: List[str] = field(default_factory=list)
    priority: int = 10
    slots: int = 1
    max_retries: int = 0


@dataclass
class TaskRuntime:
    spec: TaskSpec
    state: TaskState = TaskState.PENDING
    attempts: int = 0
    history: List[str] = field(default_factory=list)

    @property
    def deps_set(self) -> Set[str]:
        return set(self.spec.deps)
''',
            "graph.py": '''\
from typing import Dict, List, Set

from models import TaskSpec


class GraphError(ValueError):
    pass


def build_children_map(specs: Dict[str, TaskSpec]) -> Dict[str, List[str]]:
    children: Dict[str, List[str]] = {tid: [] for tid in specs}
    for tid, spec in specs.items():
        for dep in spec.deps:
            if dep not in specs:
                raise GraphError(f"unknown dependency {dep!r} for task {tid!r}")
            children[dep].append(tid)
    return children


def validate_dag(specs: Dict[str, TaskSpec]) -> None:
    """Raise GraphError if dependencies are missing or any cycle exists."""
    children = build_children_map(specs)
    roots = [tid for tid, sp in specs.items() if not sp.deps]
    visiting: Set[str] = set()
    visited: Set[str] = set()

    def dfs(node: str) -> None:
        if node in visiting:
            raise GraphError(f"cycle detected at {node!r}")
        if node in visited:
            return
        visiting.add(node)
        for nxt in children[node]:
            dfs(nxt)
        visiting.remove(node)
        visited.add(node)

    for r in roots:
        dfs(r)


def transitive_dependents(specs: Dict[str, TaskSpec], failed_id: str) -> Set[str]:
    children = build_children_map(specs)
    seen: Set[str] = set()
    stack = list(children.get(failed_id, []))
    while stack:
        cur = stack.pop()
        if cur not in seen:
            seen.add(cur)
            stack.extend(children.get(cur, []))
    return seen
''',
            "scheduler.py": '''\
from typing import Dict, List

from graph import transitive_dependents, validate_dag
from models import TaskRuntime, TaskSpec, TaskState


class DagScheduler:
    """Deterministic resource-bounded task DAG scheduler."""

    def __init__(self, specs: List[TaskSpec], total_slots: int):
        if total_slots < 1:
            raise ValueError("total_slots must be >= 1")
        self.total_slots = total_slots
        self.used_slots = 0
        self.specs: Dict[str, TaskSpec] = {s.task_id: s for s in specs}
        for s in specs:
            if s.slots < 1 or s.slots > total_slots:
                raise ValueError(f"invalid slot demand {s.slots} for {s.task_id}")
        validate_dag(self.specs)
        self.tasks: Dict[str, TaskRuntime] = {
            tid: TaskRuntime(spec=sp) for tid, sp in self.specs.items()
        }

    def available_slots(self) -> int:
        return self.total_slots - self.used_slots

    def _is_ready(self, rt: TaskRuntime) -> bool:
        if rt.state != TaskState.PENDING:
            return False
        for dep in rt.spec.deps:
            if self.tasks[dep].state != TaskState.SUCCEEDED:
                return False
        return True

    def dispatch(self) -> List[str]:
        """Start as many ready tasks as fit in available_slots; return newly started IDs."""
        ready = [rt for rt in self.tasks.values() if self._is_ready(rt)]
        ready.sort(key=lambda r: (-r.spec.priority, r.spec.task_id))
        started: List[str] = []
        for rt in ready:
            if rt.spec.slots <= self.available_slots():
                rt.state = TaskState.RUNNING
                rt.attempts += 1
                rt.history.append(f"start#{rt.attempts}")
                self.used_slots += rt.spec.slots
                started.append(rt.spec.task_id)
        return started

    def mark_succeeded(self, task_id: str) -> None:
        rt = self.tasks[task_id]
        if rt.state != TaskState.RUNNING:
            raise RuntimeError(f"task {task_id} is not RUNNING")
        rt.state = TaskState.SUCCEEDED
        rt.history.append("ok")
        self.used_slots -= rt.spec.slots

    def mark_failed(self, task_id: str) -> None:
        rt = self.tasks[task_id]
        if rt.state != TaskState.RUNNING:
            raise RuntimeError(f"task {task_id} is not RUNNING")
        rt.history.append("fail")
        if rt.attempts <= rt.spec.max_retries:
            rt.state = TaskState.PENDING
        else:
            rt.state = TaskState.FAILED
            self.used_slots -= rt.spec.slots

    def is_done(self) -> bool:
        return all(
            rt.state in (TaskState.SUCCEEDED, TaskState.FAILED, TaskState.BLOCKED)
            for rt in self.tasks.values()
        )
''',
            "tests/test_smoke.py": '''\
import unittest

from models import TaskSpec, TaskState
from scheduler import DagScheduler


class TestSmokeScheduler(unittest.TestCase):
    def test_linear_chain(self):
        sched = DagScheduler(
            [TaskSpec("a", priority=1), TaskSpec("b", deps=["a"], priority=2)],
            total_slots=2,
        )
        self.assertEqual(sched.dispatch(), ["a"])
        sched.mark_succeeded("a")
        self.assertEqual(sched.dispatch(), ["b"])
        sched.mark_succeeded("b")
        self.assertTrue(sched.is_done())
        self.assertEqual(sched.tasks["b"].state, TaskState.SUCCEEDED)


if __name__ == "__main__":
    unittest.main()
''',
        },
        "hidden_tests": {
            "tests/test_hidden_sched.py": '''\
import unittest

from graph import GraphError
from models import TaskSpec, TaskState
from scheduler import DagScheduler


class TestHiddenScheduler(unittest.TestCase):
    def test_disconnected_cycle_rejected(self):
        with self.assertRaises(GraphError):
            DagScheduler(
                [
                    TaskSpec("ok"),
                    TaskSpec("c1", deps=["c2"]),
                    TaskSpec("c2", deps=["c1"]),
                ],
                total_slots=2,
            )

    def test_retry_releases_slots_and_succeeds(self):
        sched = DagScheduler(
            [TaskSpec("a", slots=2, max_retries=1), TaskSpec("b", deps=["a"], slots=2)],
            total_slots=2,
        )
        self.assertEqual(sched.dispatch(), ["a"])
        self.assertEqual(sched.available_slots(), 0)
        sched.mark_failed("a")
        self.assertEqual(sched.available_slots(), 2)
        self.assertEqual(sched.dispatch(), ["a"])
        sched.mark_succeeded("a")
        self.assertEqual(sched.dispatch(), ["b"])
        sched.mark_succeeded("b")
        self.assertTrue(sched.is_done())
        self.assertEqual(sched.available_slots(), 2)

    def test_permanent_failure_blocks_transitive_dependents(self):
        sched = DagScheduler(
            [
                TaskSpec("a", max_retries=0),
                TaskSpec("b", deps=["a"]),
                TaskSpec("c", deps=["b"]),
                TaskSpec("other"),
            ],
            total_slots=2,
        )
        started = sched.dispatch()
        self.assertEqual(set(started), {"a", "other"})
        sched.mark_failed("a")
        sched.mark_succeeded("other")
        self.assertEqual(sched.tasks["a"].state, TaskState.FAILED)
        self.assertEqual(sched.tasks["b"].state, TaskState.BLOCKED)
        self.assertEqual(sched.tasks["c"].state, TaskState.BLOCKED)
        self.assertEqual(sched.dispatch(), [])
        self.assertTrue(sched.is_done())

    def test_priority_ordering(self):
        sched = DagScheduler(
            [
                TaskSpec("low", priority=20, slots=1),
                TaskSpec("high_b", priority=1, slots=1),
                TaskSpec("high_a", priority=1, slots=1),
                TaskSpec("mid", priority=5, slots=1),
            ],
            total_slots=2,
        )
        self.assertEqual(sched.dispatch(), ["high_a", "high_b"])


if __name__ == "__main__":
    unittest.main()
''',
        },
        "ref_files": {
            "graph.py": '''\
from typing import Dict, List, Set

from models import TaskSpec


class GraphError(ValueError):
    pass


def build_children_map(specs: Dict[str, TaskSpec]) -> Dict[str, List[str]]:
    children: Dict[str, List[str]] = {tid: [] for tid in specs}
    for tid, spec in specs.items():
        for dep in spec.deps:
            if dep not in specs:
                raise GraphError(f"unknown dependency {dep!r} for task {tid!r}")
            children[dep].append(tid)
    return children


def validate_dag(specs: Dict[str, TaskSpec]) -> None:
    children = build_children_map(specs)
    visiting: Set[str] = set()
    visited: Set[str] = set()

    def dfs(node: str) -> None:
        if node in visiting:
            raise GraphError(f"cycle detected at {node!r}")
        if node in visited:
            return
        visiting.add(node)
        for nxt in children[node]:
            dfs(nxt)
        visiting.remove(node)
        visited.add(node)

    for tid in specs:
        if tid not in visited:
            dfs(tid)


def transitive_dependents(specs: Dict[str, TaskSpec], failed_id: str) -> Set[str]:
    children = build_children_map(specs)
    seen: Set[str] = set()
    stack = list(children.get(failed_id, []))
    while stack:
        cur = stack.pop()
        if cur not in seen:
            seen.add(cur)
            stack.extend(children.get(cur, []))
    return seen
''',
            "scheduler.py": '''\
from typing import Dict, List

from graph import transitive_dependents, validate_dag
from models import TaskRuntime, TaskSpec, TaskState


class DagScheduler:
    def __init__(self, specs: List[TaskSpec], total_slots: int):
        if total_slots < 1:
            raise ValueError("total_slots must be >= 1")
        self.total_slots = total_slots
        self.used_slots = 0
        self.specs: Dict[str, TaskSpec] = {s.task_id: s for s in specs}
        for s in specs:
            if s.slots < 1 or s.slots > total_slots:
                raise ValueError(f"invalid slot demand {s.slots} for {s.task_id}")
        validate_dag(self.specs)
        self.tasks: Dict[str, TaskRuntime] = {
            tid: TaskRuntime(spec=sp) for tid, sp in self.specs.items()
        }

    def available_slots(self) -> int:
        return self.total_slots - self.used_slots

    def _is_ready(self, rt: TaskRuntime) -> bool:
        if rt.state != TaskState.PENDING:
            return False
        for dep in rt.spec.deps:
            if self.tasks[dep].state != TaskState.SUCCEEDED:
                return False
        return True

    def dispatch(self) -> List[str]:
        ready = [rt for rt in self.tasks.values() if self._is_ready(rt)]
        ready.sort(key=lambda r: (r.spec.priority, r.spec.task_id))
        started: List[str] = []
        for rt in ready:
            if rt.spec.slots <= self.available_slots():
                rt.state = TaskState.RUNNING
                rt.attempts += 1
                rt.history.append(f"start#{rt.attempts}")
                self.used_slots += rt.spec.slots
                started.append(rt.spec.task_id)
        return started

    def mark_succeeded(self, task_id: str) -> None:
        rt = self.tasks[task_id]
        if rt.state != TaskState.RUNNING:
            raise RuntimeError(f"task {task_id} is not RUNNING")
        rt.state = TaskState.SUCCEEDED
        rt.history.append("ok")
        self.used_slots -= rt.spec.slots

    def mark_failed(self, task_id: str) -> None:
        rt = self.tasks[task_id]
        if rt.state != TaskState.RUNNING:
            raise RuntimeError(f"task {task_id} is not RUNNING")
        rt.history.append("fail")
        self.used_slots -= rt.spec.slots
        if rt.attempts <= rt.spec.max_retries:
            rt.state = TaskState.PENDING
        else:
            rt.state = TaskState.FAILED
            for dep_id in transitive_dependents(self.specs, task_id):
                dep_rt = self.tasks[dep_id]
                if dep_rt.state == TaskState.PENDING:
                    dep_rt.state = TaskState.BLOCKED

    def is_done(self) -> bool:
        return all(
            rt.state in (TaskState.SUCCEEDED, TaskState.FAILED, TaskState.BLOCKED)
            for rt in self.tasks.values()
        )
''',
        },
    },
    # ------------------------------------------------------------------
    # 3. Multi-file Trie HTTP Router + Middleware Chain
    # ------------------------------------------------------------------
    {
        "id": "deep_03_http_router",
        "prompt": (
            "Inspect this HTTP router package (`trie.py`, `middleware.py`, `router.py`, `tests/test_smoke.py`). "
            "Use `read` and surgical `edit` (avoid rewriting whole files with `write`) to fix all bugs so "
            "`python3 -m unittest discover -s tests` passes AND all routing invariants hold:\n"
            "1) Route precedence MUST be: static segment > `:param` segment > `*wildcard` segment regardless of registration order.\n"
            "2) If a path matches a route for OTHER HTTP methods but not the requested method, return status `405` with header `Allow` containing sorted comma-space-separated allowed methods (e.g., `'GET, POST'`), NOT `404`.\n"
            "3) Middleware wraps handlers in registration order (first added = outermost); if a middleware returns a response without calling `nxt(req)`, inner middleware and handler must not execute, while outer middleware post-processing still runs once.\n"
            "4) Backtracking: if a static prefix matches partially and fails deeper down, the trie must still backtrack to try `:param` or `*wildcard` siblings.\n"
            "Do not edit files under `tests/`. Verify with bash and reply DONE."
        ),
        "files": {
            "trie.py": '''\
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class TrieNode:
    static: Dict[str, "TrieNode"] = field(default_factory=dict)
    param_name: Optional[str] = None
    param_child: Optional["TrieNode"] = None
    wild_name: Optional[str] = None
    wild_child: Optional["TrieNode"] = None
    handlers: Dict[str, Any] = field(default_factory=dict)


class RouteTrie:
    """Segment trie supporting static, :param, and *wildcard routes."""

    def __init__(self) -> None:
        self.root = TrieNode()

    @staticmethod
    def _split(path: str) -> List[str]:
        stripped = path.strip("/")
        return [] if not stripped else stripped.split("/")

    def add(self, method: str, path: str, handler: Any) -> None:
        node = self.root
        segs = self._split(path)
        for seg in segs:
            if seg.startswith("*"):
                name = seg[1:]
                if node.wild_child is None:
                    node.wild_name = name
                    node.wild_child = TrieNode()
                node = node.wild_child
                break
            elif seg.startswith(":"):
                name = seg[1:]
                if node.param_child is None:
                    node.param_name = name
                    node.param_child = TrieNode()
                node = node.param_child
            else:
                node = node.static.setdefault(seg, TrieNode())
        node.handlers[method.upper()] = handler

    def match(self, method: str, path: str) -> Tuple[Optional[Any], Dict[str, str], List[str]]:
        """Return (handler_or_None, params, allowed_methods_for_matched_path)."""
        segs = self._split(path)
        method_u = method.upper()
        node = self.root
        params: Dict[str, str] = {}
        i = 0
        while i < len(segs):
            seg = segs[i]
            if node.param_child is not None:
                params[node.param_name or "param"] = seg
                node = node.param_child
                i += 1
            elif seg in node.static:
                node = node.static[seg]
                i += 1
            elif node.wild_child is not None:
                params[node.wild_name or "rest"] = "/".join(segs[i:])
                node = node.wild_child
                i = len(segs)
            else:
                return None, {}, []
        allowed = sorted(node.handlers.keys())
        return node.handlers.get(method_u), params, allowed
''',
            "middleware.py": '''\
from dataclasses import dataclass, field
from typing import Callable, Dict, List


@dataclass
class Request:
    method: str
    path: str
    headers: Dict[str, str] = field(default_factory=dict)
    params: Dict[str, str] = field(default_factory=dict)


@dataclass
class Response:
    status: int
    body: str = ""
    headers: Dict[str, str] = field(default_factory=dict)


Handler = Callable[[Request], Response]
Middleware = Callable[[Request, Handler], Response]


def compose_middleware(middlewares: List[Middleware], endpoint: Handler) -> Handler:
    """Wrap endpoint so middlewares[0] is outermost and middlewares[-1] is innermost."""
    fn = endpoint
    for mw in middlewares:
        prev = fn
        def wrapped(req: Request, _mw: Middleware = mw, _prev: Handler = prev) -> Response:
            return _mw(req, _prev)
        fn = wrapped
    return fn
''',
            "router.py": '''\
from typing import List

from middleware import Handler, Middleware, Request, Response, compose_middleware
from trie import RouteTrie


class Router:
    def __init__(self) -> None:
        self.trie = RouteTrie()
        self.middlewares: List[Middleware] = []

    def use(self, mw: Middleware) -> None:
        self.middlewares.append(mw)

    def add_route(self, method: str, path: str, handler: Handler) -> None:
        self.trie.add(method, path, handler)

    def handle(self, req: Request) -> Response:
        handler, params, allowed = self.trie.match(req.method, req.path)
        req.params = params
        if handler is None:
            def not_found(_r: Request) -> Response:
                return Response(status=404, body="Not Found")
            return compose_middleware(self.middlewares, not_found)(req)
        return compose_middleware(self.middlewares, handler)(req)
''',
            "tests/test_smoke.py": '''\
import unittest

from middleware import Request, Response
from router import Router


class TestSmokeRouter(unittest.TestCase):
    def test_basic_param(self):
        r = Router()
        r.add_route("GET", "/users/:id", lambda req: Response(200, f"user:{req.params['id']}"))
        resp = r.handle(Request("GET", "/users/42"))
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.body, "user:42")


if __name__ == "__main__":
    unittest.main()
''',
        },
        "hidden_tests": {
            "tests/test_hidden_router.py": '''\
import unittest

from middleware import Request, Response
from router import Router


class TestHiddenRouter(unittest.TestCase):
    def test_static_beats_param_regardless_of_order(self):
        r = Router()
        r.add_route("GET", "/users/:id", lambda req: Response(200, f"param:{req.params['id']}"))
        r.add_route("GET", "/users/me", lambda req: Response(200, "static:me"))
        self.assertEqual(r.handle(Request("GET", "/users/me")).body, "static:me")
        self.assertEqual(r.handle(Request("GET", "/users/99")).body, "param:99")

    def test_backtracking_from_static_to_param_and_wildcard(self):
        r = Router()
        r.add_route("GET", "/files/special/meta", lambda req: Response(200, "meta"))
        r.add_route("GET", "/files/:bucket/raw", lambda req: Response(200, f"raw:{req.params['bucket']}"))
        r.add_route("GET", "/files/*rest", lambda req: Response(200, f"wild:{req.params['rest']}"))
        self.assertEqual(r.handle(Request("GET", "/files/special/meta")).body, "meta")
        self.assertEqual(r.handle(Request("GET", "/files/special/raw")).body, "raw:special")
        self.assertEqual(r.handle(Request("GET", "/files/special/other/x.txt")).body, "wild:special/other/x.txt")

    def test_405_with_allow_header(self):
        r = Router()
        r.add_route("POST", "/items/:id", lambda req: Response(201, "created"))
        r.add_route("GET", "/items/:id", lambda req: Response(200, "ok"))
        resp = r.handle(Request("DELETE", "/items/7"))
        self.assertEqual(resp.status, 405)
        self.assertEqual(resp.headers.get("Allow"), "GET, POST")

    def test_middleware_order_and_short_circuit(self):
        r = Router()
        trace = []

        def outer(req, nxt):
            trace.append("outer:before")
            resp = nxt(req)
            resp.headers["X-Outer"] = "1"
            trace.append("outer:after")
            return resp

        def auth(req, nxt):
            trace.append("auth:before")
            if req.headers.get("Auth") != "ok":
                return Response(401, "denied")
            return nxt(req)

        r.use(outer)
        r.use(auth)
        r.add_route("GET", "/secret", lambda req: (trace.append("handler"), Response(200, "top"))[1])

        denied = r.handle(Request("GET", "/secret"))
        self.assertEqual(denied.status, 401)
        self.assertEqual(denied.headers.get("X-Outer"), "1")
        self.assertEqual(trace, ["outer:before", "auth:before", "outer:after"])

        trace.clear()
        ok = r.handle(Request("GET", "/secret", headers={"Auth": "ok"}))
        self.assertEqual(ok.status, 200)
        self.assertEqual(trace, ["outer:before", "auth:before", "handler", "outer:after"])


if __name__ == "__main__":
    unittest.main()
''',
        },
        "ref_files": {
            "trie.py": '''\
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class TrieNode:
    static: Dict[str, "TrieNode"] = field(default_factory=dict)
    param_name: Optional[str] = None
    param_child: Optional["TrieNode"] = None
    wild_name: Optional[str] = None
    wild_child: Optional["TrieNode"] = None
    handlers: Dict[str, Any] = field(default_factory=dict)


class RouteTrie:
    def __init__(self) -> None:
        self.root = TrieNode()

    @staticmethod
    def _split(path: str) -> List[str]:
        stripped = path.strip("/")
        return [] if not stripped else stripped.split("/")

    def add(self, method: str, path: str, handler: Any) -> None:
        node = self.root
        segs = self._split(path)
        for seg in segs:
            if seg.startswith("*"):
                name = seg[1:]
                if node.wild_child is None:
                    node.wild_name = name
                    node.wild_child = TrieNode()
                node = node.wild_child
                break
            elif seg.startswith(":"):
                name = seg[1:]
                if node.param_child is None:
                    node.param_name = name
                    node.param_child = TrieNode()
                node = node.param_child
            else:
                node = node.static.setdefault(seg, TrieNode())
        node.handlers[method.upper()] = handler

    def match(self, method: str, path: str) -> Tuple[Optional[Any], Dict[str, str], List[str]]:
        segs = self._split(path)
        method_u = method.upper()
        fallback_allowed: List[str] = []

        def dfs(node: TrieNode, idx: int, params: Dict[str, str]) -> Optional[Tuple[Any, Dict[str, str], List[str]]]:
            nonlocal fallback_allowed
            if idx == len(segs):
                if node.handlers:
                    allowed = sorted(node.handlers.keys())
                    if method_u in node.handlers:
                        return node.handlers[method_u], dict(params), allowed
                    if not fallback_allowed:
                        fallback_allowed = allowed
                return None

            seg = segs[idx]
            if seg in node.static:
                res = dfs(node.static[seg], idx + 1, params)
                if res is not None:
                    return res

            if node.param_child is not None:
                pname = node.param_name or "param"
                params[pname] = seg
                res = dfs(node.param_child, idx + 1, params)
                params.pop(pname, None)
                if res is not None:
                    return res

            if node.wild_child is not None:
                wname = node.wild_name or "rest"
                params[wname] = "/".join(segs[idx:])
                res = dfs(node.wild_child, len(segs), params)
                params.pop(wname, None)
                if res is not None:
                    return res

            return None

        found = dfs(self.root, 0, {})
        if found is not None:
            return found
        return None, {}, fallback_allowed
''',
            "middleware.py": '''\
from dataclasses import dataclass, field
from typing import Callable, Dict, List


@dataclass
class Request:
    method: str
    path: str
    headers: Dict[str, str] = field(default_factory=dict)
    params: Dict[str, str] = field(default_factory=dict)


@dataclass
class Response:
    status: int
    body: str = ""
    headers: Dict[str, str] = field(default_factory=dict)


Handler = Callable[[Request], Response]
Middleware = Callable[[Request, Handler], Response]


def compose_middleware(middlewares: List[Middleware], endpoint: Handler) -> Handler:
    fn = endpoint
    for mw in reversed(middlewares):
        prev = fn
        def wrapped(req: Request, _mw: Middleware = mw, _prev: Handler = prev) -> Response:
            return _mw(req, _prev)
        fn = wrapped
    return fn
''',
            "router.py": '''\
from typing import List

from middleware import Handler, Middleware, Request, Response, compose_middleware
from trie import RouteTrie


class Router:
    def __init__(self) -> None:
        self.trie = RouteTrie()
        self.middlewares: List[Middleware] = []

    def use(self, mw: Middleware) -> None:
        self.middlewares.append(mw)

    def add_route(self, method: str, path: str, handler: Handler) -> None:
        self.trie.add(method, path, handler)

    def handle(self, req: Request) -> Response:
        handler, params, allowed = self.trie.match(req.method, req.path)
        req.params = params
        if handler is None:
            if allowed:
                allow_hdr = ", ".join(allowed)
                def method_not_allowed(_r: Request) -> Response:
                    return Response(status=405, body="Method Not Allowed", headers={"Allow": allow_hdr})
                return compose_middleware(self.middlewares, method_not_allowed)(req)
            def not_found(_r: Request) -> Response:
                return Response(status=404, body="Not Found")
            return compose_middleware(self.middlewares, not_found)(req)
        return compose_middleware(self.middlewares, handler)(req)
''',
        },
    },
    # ------------------------------------------------------------------
    # 4. Multi-file CSV Query Engine (RFC-4180 + Filter + GroupBy + OrderBy)
    # ------------------------------------------------------------------
    {
        "id": "deep_04_csv_query",
        "prompt": (
            "Inspect this CSV query engine (`csv_reader.py`, `query_plan.py`, `executor.py`, `tests/test_smoke.py`). "
            "Use `read` and surgical `edit` (avoid rewriting whole files with `write`) to fix all bugs so "
            "`python3 -m unittest discover -s tests` passes AND all query invariants hold:\n"
            "1) `parse_csv()` must follow RFC-4180: quoted fields containing commas, escaped double quotes (`\"\"` -> `\"`), and CRLF/LF line endings.\n"
            "2) `ORDER BY` sorting must compare numerically when all non-empty values in the sort column parse as floats/ints (so `10 > 2`, not `'10' < '2'`), and preserve empty/None values last.\n"
            "3) `GROUP BY` aggregation (`count`, `sum`, `avg`) must skip empty strings in `sum`/`avg` (counting only numeric values for `avg`), while `count` counts all rows in the group; groups must be deterministic.\n"
            "Do not edit files under `tests/`. Verify with bash and reply DONE."
        ),
        "files": {
            "csv_reader.py": '''\
from typing import Dict, List


def parse_csv_rows(text: str) -> List[List[str]]:
    """Parse RFC-4180 CSV text into rows of string fields."""
    rows: List[List[str]] = []
    for raw_line in text.splitlines():
        if not raw_line.strip():
            continue
        fields = [f.strip().strip('"') for f in raw_line.split(",")]
        rows.append(fields)
    return rows


def load_table(text: str) -> List[Dict[str, str]]:
    rows = parse_csv_rows(text)
    if not rows:
        return []
    header = rows[0]
    table: List[Dict[str, str]] = []
    for row in rows[1:]:
        padded = row + [""] * max(0, len(header) - len(row))
        table.append({header[i]: padded[i] for i in range(len(header))})
    return table
''',
            "query_plan.py": '''\
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class QueryPlan:
    where: Optional[Callable[[Dict[str, str]], bool]] = None
    group_by: Optional[str] = None
    aggs: List[Tuple[str, str, str]] = field(default_factory=list)  # (alias, fn: count|sum|avg, col)
    order_by: Optional[Tuple[str, bool]] = None  # (col, descending)
    limit: Optional[int] = None


def try_float(val: object) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None
''',
            "executor.py": '''\
from collections import defaultdict
from typing import Any, Dict, List

from query_plan import QueryPlan, try_float


def _apply_group_by(rows: List[Dict[str, Any]], plan: QueryPlan) -> List[Dict[str, Any]]:
    assert plan.group_by is not None
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[str(r.get(plan.group_by, ""))].append(r)
    out: List[Dict[str, Any]] = []
    for gval in sorted(buckets.keys()):
        grp = buckets[gval]
        rec: Dict[str, Any] = {plan.group_by: gval}
        for alias, fn, col in plan.aggs:
            if fn == "count":
                rec[alias] = len(grp)
            elif fn == "sum":
                rec[alias] = sum(float(r[col]) for r in grp)
            elif fn == "avg":
                vals = [float(r[col]) if r.get(col, "") != "" else 0.0 for r in grp]
                rec[alias] = sum(vals) / len(vals) if vals else 0.0
            else:
                raise ValueError(f"unknown agg fn: {fn}")
        out.append(rec)
    return out


def _apply_order_by(rows: List[Dict[str, Any]], col: str, desc: bool) -> List[Dict[str, Any]]:
    return sorted(rows, key=lambda r: str(r.get(col, "")), reverse=desc)


def execute_query(table: List[Dict[str, str]], plan: QueryPlan) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = [dict(r) for r in table]
    if plan.where is not None:
        rows = [r for r in rows if plan.where(r)]
    if plan.group_by is not None:
        rows = _apply_group_by(rows, plan)
    if plan.order_by is not None:
        col, desc = plan.order_by
        rows = _apply_order_by(rows, col, desc)
    if plan.limit is not None:
        rows = rows[: plan.limit]
    return rows
''',
            "tests/test_smoke.py": '''\
import unittest

from csv_reader import load_table
from executor import execute_query
from query_plan import QueryPlan


class TestSmokeCSV(unittest.TestCase):
    def test_simple_filter(self):
        csv = "name,dept,score\\nAlice,eng,90\\nBob,sales,70\\n"
        t = load_table(csv)
        res = execute_query(t, QueryPlan(where=lambda r: r["dept"] == "eng"))
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["name"], "Alice")


if __name__ == "__main__":
    unittest.main()
''',
        },
        "hidden_tests": {
            "tests/test_hidden_csv.py": '''\
import unittest

from csv_reader import load_table
from executor import execute_query
from query_plan import QueryPlan


class TestHiddenCSV(unittest.TestCase):
    def test_rfc4180_quotes_and_commas(self):
        csv = 'id,note,val\\r\\n1,"hello, ""world""",10\\r\\n2,"plain",2\\r\\n3,"a,b,c",\\r\\n'
        t = load_table(csv)
        self.assertEqual(len(t), 3)
        self.assertEqual(t[0]["note"], 'hello, "world"')
        self.assertEqual(t[2]["note"], "a,b,c")
        self.assertEqual(t[2]["val"], "")

    def test_numeric_order_by_and_empty_last(self):
        csv = "name,score\\na,2\\nb,10\\nc,\\nd,100\\n"
        t = load_table(csv)
        asc = execute_query(t, QueryPlan(order_by=("score", False)))
        self.assertEqual([r["name"] for r in asc], ["a", "b", "d", "c"])
        desc = execute_query(t, QueryPlan(order_by=("score", True)))
        self.assertEqual([r["name"] for r in desc], ["d", "b", "a", "c"])

    def test_group_by_with_blanks(self):
        csv = "team,pts\\nred,10\\nred,\\nred,20\\nblue,5\\nblue,15\\n"
        t = load_table(csv)
        res = execute_query(
            t,
            QueryPlan(
                group_by="team",
                aggs=[("n", "count", "pts"), ("tot", "sum", "pts"), ("mean", "avg", "pts")],
                order_by=("tot", True),
            ),
        )
        self.assertEqual(res[0]["team"], "red")
        self.assertEqual(res[0]["n"], 3)
        self.assertAlmostEqual(res[0]["tot"], 30.0)
        self.assertAlmostEqual(res[0]["mean"], 15.0)
        self.assertEqual(res[1]["team"], "blue")
        self.assertAlmostEqual(res[1]["mean"], 10.0)


if __name__ == "__main__":
    unittest.main()
''',
        },
        "ref_files": {
            "csv_reader.py": '''\
from typing import Dict, List


def parse_csv_rows(text: str) -> List[List[str]]:
    rows: List[List[str]] = []
    row: List[str] = []
    buf: List[str] = []
    in_quotes = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_quotes:
            if ch == '"':
                if i + 1 < n and text[i + 1] == '"':
                    buf.append('"')
                    i += 2
                    continue
                in_quotes = False
                i += 1
                continue
            buf.append(ch)
            i += 1
        else:
            if ch == '"' and not buf:
                in_quotes = True
                i += 1
            elif ch == ",":
                row.append("".join(buf))
                buf = []
                i += 1
            elif ch in ("\\r", "\\n"):
                row.append("".join(buf))
                buf = []
                if any(f != "" for f in row) or len(row) > 1:
                    rows.append(row)
                row = []
                if ch == "\\r" and i + 1 < n and text[i + 1] == "\\n":
                    i += 2
                else:
                    i += 1
            else:
                buf.append(ch)
                i += 1
    if buf or row:
        row.append("".join(buf))
        if any(f != "" for f in row) or len(row) > 1:
            rows.append(row)
    return rows


def load_table(text: str) -> List[Dict[str, str]]:
    rows = parse_csv_rows(text)
    if not rows:
        return []
    header = rows[0]
    table: List[Dict[str, str]] = []
    for row in rows[1:]:
        padded = row + [""] * max(0, len(header) - len(row))
        table.append({header[i]: padded[i] for i in range(len(header))})
    return table
''',
            "executor.py": '''\
from collections import defaultdict
from typing import Any, Dict, List

from query_plan import QueryPlan, try_float


def _apply_group_by(rows: List[Dict[str, Any]], plan: QueryPlan) -> List[Dict[str, Any]]:
    assert plan.group_by is not None
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[str(r.get(plan.group_by, ""))].append(r)
    out: List[Dict[str, Any]] = []
    for gval in sorted(buckets.keys()):
        grp = buckets[gval]
        rec: Dict[str, Any] = {plan.group_by: gval}
        for alias, fn, col in plan.aggs:
            if fn == "count":
                rec[alias] = len(grp)
            elif fn == "sum":
                nums = [v for r in grp if (v := try_float(r.get(col))) is not None]
                rec[alias] = sum(nums)
            elif fn == "avg":
                nums = [v for r in grp if (v := try_float(r.get(col))) is not None]
                rec[alias] = (sum(nums) / len(nums)) if nums else 0.0
            else:
                raise ValueError(f"unknown agg fn: {fn}")
        out.append(rec)
    return out


def _apply_order_by(rows: List[Dict[str, Any]], col: str, desc: bool) -> List[Dict[str, Any]]:
    non_empty = [r for r in rows if r.get(col) not in (None, "")]
    empty = [r for r in rows if r.get(col) in (None, "")]
    all_num = bool(non_empty) and all(try_float(r.get(col)) is not None for r in non_empty)
    if all_num:
        non_empty.sort(key=lambda r: try_float(r.get(col)), reverse=desc)  # type: ignore[arg-type]
    else:
        non_empty.sort(key=lambda r: str(r.get(col, "")), reverse=desc)
    return non_empty + empty


def execute_query(table: List[Dict[str, str]], plan: QueryPlan) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = [dict(r) for r in table]
    if plan.where is not None:
        rows = [r for r in rows if plan.where(r)]
    if plan.group_by is not None:
        rows = _apply_group_by(rows, plan)
    if plan.order_by is not None:
        col, desc = plan.order_by
        rows = _apply_order_by(rows, col, desc)
    if plan.limit is not None:
        rows = rows[: plan.limit]
    return rows
''',
        },
    },
]
