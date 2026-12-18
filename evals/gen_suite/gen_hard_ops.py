"""Standalone repair fixtures. Derive initial trees from working sources."""


def change(source, old, new):
    if source.count(old) != 1:
        raise ValueError(old)
    return source.replace(old, new)


def task(name, category, prompt, files, smoke, hidden, repairs, **extra):
    def command(pattern):
        return ['python3', '-m', 'unittest', 'discover', '-s', 'tests', '-p', pattern]

    return dict(id=name, category=category, prompt=prompt.strip(),
                files={**files, 'tests/test_smoke.py': smoke},
                protected_files=['tests/test_smoke.py'],
                smoke_cmd=command('test_smoke.py'),
                hidden_tests={'tests/test_hidden.py': hidden},
                hidden_cmd=command('test_hidden.py'), ref_files=repairs, **extra)


TXN = '''from enum import Enum, auto

from versions import DELETED


class State(Enum):
    OPEN = auto()
    ABORTED = auto()
    COMMITTED = auto()


class Transaction:
    def __init__(self, database, snapshot):
        self._db = database
        self._snapshot = snapshot
        self._pending = {}
        self.state = State.OPEN
        self.commit_id = None

    @property
    def snapshot(self):
        return self._snapshot

    def _check(self):
        if self.state is not State.OPEN:
            raise RuntimeError('transaction is closed')

    def get(self, key, default=None):
        self._check()
        if key in self._pending:
            value = self._pending[key]
        else:
            value = self._db.read(key, self.snapshot)
        return default if value is DELETED else value

    def put(self, key, value):
        self._check()
        self._pending[key] = value

    def delete(self, key):
        self._check()
        self._pending[key] = DELETED

    def commit(self):
        self._check()
        try:
            self.commit_id = self._db.publish(self, self._pending)
        except Exception:
            self.abort()
            raise
        self.state = State.COMMITTED
        self._close()
        return self.commit_id

    def abort(self):
        self._check()
        self.state = State.ABORTED
        self._close()

    def _close(self):
        self._pending.clear()
        self._db.release(self)

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, kind, value, traceback):
        if self.state is State.OPEN:
            if kind is None:
                self.commit()
            else:
                self.abort()
'''

VERSIONS = '''from bisect import bisect_right
from dataclasses import dataclass


DELETED = object()


@dataclass(frozen=True)
class Version:
    stamp: int
    value: object

    @property
    def tombstone(self):
        return self.value is DELETED


class History:
    """Append-only until compacted under the database lock."""

    def __init__(self):
        self._timestamps = []
        self._entries = []

    def __len__(self):
        return len(self._entries)

    def append(self, stamp, value):
        if self._timestamps and stamp <= self._timestamps[-1]:
            raise ValueError('non-monotonic stamp')
        self._entries.append(Version(stamp, value))
        self._timestamps.append(stamp)

    def position(self, snapshot):
        return bisect_right(self._timestamps, snapshot) - 1

    def lookup(self, snapshot):
        index = self.position(snapshot)
        if index < 0:
            return DELETED
        return self._entries[index].value

    def changed_after(self, snapshot):
        if not self._entries:
            return False
        latest = self._entries[-1]
        return latest.stamp > snapshot

    def discard_prefix(self, count):
        if count < 0 or count >= len(self):
            raise ValueError('must retain head')
        del self._entries[:count]
        del self._timestamps[:count]

    def stamps(self):
        return tuple(self._timestamps)
'''

GC = '''from dataclasses import dataclass


@dataclass
class Collection:
    horizon: int
    scanned: int = 0
    reclaimed: int = 0

    def compact(self, chain):
        self.scanned += len(chain)
        anchor = chain.position(self.horizon)
        if anchor <= 0:
            return
        chain.discard_prefix(anchor)
        self.reclaimed += anchor


def collect(histories, snapshots, clock):
    horizon = min(snapshots, default=clock)
    report = Collection(horizon)
    for chain in histories.values():
        report.compact(chain)
    return report
'''

DB = '''from pathlib import Path
from runpy import run_path
from threading import RLock

from txn import Transaction
from versions import DELETED, History

# The interpreter already owns the top-level module name gc.
collect = run_path(str(Path(__file__).with_name('gc.py')))['collect']


class ConflictError(RuntimeError):
    def __init__(self, key):
        self.key = key
        super().__init__('write conflict on %r' % (key,))


class DB:
    """Shared database. Each transaction belongs to one caller."""

    def __init__(self):
        self._lock = RLock()
        self._clock = 0
        self._active = set()
        self._chains = {}

    @property
    def clock(self):
        with self._lock:
            return self._clock

    def begin(self):
        with self._lock:
            txn = Transaction(self, self._clock)
            self._active.add(txn)
            return txn

    def release(self, txn):
        with self._lock:
            self._active.remove(txn)

    def read(self, key, snapshot):
        with self._lock:
            chain = self._chains.get(key)
            if chain is None:
                return DELETED
            return chain.lookup(snapshot)

    def publish(self, txn, writes):
        with self._lock:
            if not writes:
                return txn.snapshot
            for key in writes:
                chain = self._chains.get(key)
                if chain and chain.changed_after(txn.snapshot):
                    raise ConflictError(key)

            stamp = self._clock + 1
            for key, value in writes.items():
                if key not in self._chains:
                    self._chains[key] = History()
                self._chains[key].append(stamp, value)
            self._clock = stamp
            return stamp

    def gc(self):
        with self._lock:
            snapshots = [t.snapshot for t in self._active]
            report = collect(self._chains, snapshots, self._clock)
            return report.reclaimed

    def stamps(self, key):
        with self._lock:
            chain = self._chains.get(key)
            return chain.stamps() if chain else ()
'''

MV_SMOKE = '''import unittest
from db import DB


class Basic(unittest.TestCase):
    def test_roundtrip(self):
        db = DB()
        with db.begin() as writer:
            writer.put('k', 4)
            self.assertEqual(writer.get('k'), 4)
        with db.begin() as reader:
            self.assertEqual(reader.get('k'), 4)
'''

MV_HIDDEN = '''import unittest
from db import DB, ConflictError


class Schedules(unittest.TestCase):
    def setUp(self):
        self.db = DB()

    def write(self, key, value):
        with self.db.begin() as t:
            t.put(key, value)
        return t.commit_id

    def test_visibility(self):
        self.write('x', 0)
        old = self.db.begin()
        with self.db.begin() as w:
            w.delete('x')
            w.put('y', 2)
            self.assertEqual(old.get('x'), 0)
            self.assertIsNone(old.get('y'))
        self.assertEqual(old.get('x'), 0)
        self.assertIsNone(old.get('y'))
        old.put('x', 8)
        old.delete('x')
        self.assertEqual(old.get('x', 42), 42)
        old.abort()
        with self.db.begin() as t:
            self.assertIsNone(t.get('x'))

    def test_deleted_head_conflicts_atomically(self):
        self.write('x', 1)
        loser = self.db.begin()
        loser.put('other', 3)
        loser.put('x', 4)
        with self.db.begin() as winner:
            winner.delete('x')
        self.db.gc()
        with self.assertRaises(ConflictError):
            loser.commit()
        with self.assertRaises(RuntimeError):
            loser.get('x')
        with self.db.begin() as check:
            self.assertIsNone(check.get('other'))
            self.assertIsNone(check.get('x'))
        self.assertEqual(self.db.gc(), 1)

    def test_disjoint_and_same_key(self):
        a, b = self.db.begin(), self.db.begin()
        a.get('k')
        self.write('k', 7)
        a.put('different', 8)
        a.commit()
        b.delete('k')
        with self.assertRaises(ConflictError):
            b.commit()

    def test_staggered_horizons(self):
        self.write('k', 0)
        anchor = self.write('k', 1)
        self.write('noise', 2)
        old = self.db.begin()
        peer = self.db.begin()
        mid = self.write('k', 3)
        recent = self.db.begin()
        head = self.write('k', 4)
        peer.abort()
        self.assertEqual(self.db.gc(), 1)
        self.assertEqual(self.db.stamps('k'), (anchor, mid, head))
        self.assertEqual(old.get('k'), 1)
        old.commit()
        self.assertEqual(self.db.gc(), 1)
        self.assertEqual(self.db.stamps('k'), (mid, head))
        recent.abort()
        self.assertEqual(self.db.gc(), 1)
        self.assertEqual(self.db.stamps('k'), (head,))
'''


STAGE = '''import asyncio
from dataclasses import dataclass
from typing import Callable


class Exhausted(Exception):
    def __init__(self, stage, attempts, cause):
        super().__init__(str(cause))
        self.stage = stage
        self.attempts = attempts
        self.cause = cause


@dataclass(frozen=True)
class Stage:
    name: str
    transform: Callable
    retries: int = 0
    delay: float = 0

    def __post_init__(self):
        if not self.name:
            raise ValueError('empty stage name')
        if self.retries < 0 or self.delay < 0:
            raise ValueError('invalid retry policy')

    async def execute(self, value, metrics):
        attempt = 0
        while True:
            attempt += 1
            metrics.started(self.name, attempt)
            try:
                result = await self.transform(value)
            except Exception as exc:
                metrics.failed(self.name)
                if attempt > self.retries:
                    raise Exhausted(self.name, attempt, exc) from exc
                await asyncio.sleep(self.delay)
            else:
                metrics.succeeded(self.name)
                return result
'''

DLQ = '''from dataclasses import dataclass


@dataclass(frozen=True)
class Letter:
    sequence: int
    item: object
    stage: str
    attempts: int
    error: str


class DeadLetterQueue:
    def __init__(self):
        self._letters = {}

    def record(self, envelope, failure):
        letter = Letter(
            sequence=envelope.sequence,
            item=envelope.payload,
            stage=failure.stage,
            attempts=failure.attempts,
            error=str(failure.cause),
        )
        self._letters[letter.sequence] = letter

    def __len__(self):
        return len(self._letters)

    def __iter__(self):
        return iter(self._letters.values())

    def for_stage(self, name):
        return [letter for letter in self if letter.stage == name]
'''

METRICS = '''from collections import defaultdict
from dataclasses import asdict, dataclass


@dataclass
class StageCounts:
    attempts: int = 0
    retries: int = 0
    failures: int = 0
    successes: int = 0


class Metrics:
    def __init__(self):
        self.accepted = 0
        self.completed = 0
        self.rejected = 0
        self.stages = defaultdict(StageCounts)

    def started(self, name, attempt):
        counts = self.stages[name]
        counts.attempts += 1
        if attempt > 1:
            counts.retries += 1

    def failed(self, name):
        self.stages[name].failures += 1

    def succeeded(self, name):
        self.stages[name].successes += 1

    @property
    def outstanding(self):
        return self.accepted - self.completed - self.rejected

    def snapshot(self):
        return {
            'accepted': self.accepted,
            'completed': self.completed,
            'rejected': self.rejected,
            'outstanding': self.outstanding,
            'stages': {
                name: asdict(counts)
                for name, counts in self.stages.items()
            },
        }
'''

PIPELINE = '''import asyncio
from dataclasses import dataclass
from enum import Enum, auto

from dlq import DeadLetterQueue
from metrics import Metrics
from stage import Exhausted


@dataclass(frozen=True)
class Envelope:
    sequence: int
    payload: object


class State(Enum):
    NEW = auto()
    RUNNING = auto()
    CLOSING = auto()
    CLOSED = auto()


class Pipeline:
    def __init__(self, stages, capacity=16, concurrency=1):
        if capacity < 1 or concurrency < 1:
            raise ValueError('positive capacity and concurrency required')
        self.stages = tuple(stages)
        self.queue = asyncio.Queue(maxsize=capacity)
        self.concurrency = concurrency
        self.metrics = Metrics()
        self.dlq = DeadLetterQueue()
        self.results = []
        self._workers = []
        self._state = State.NEW
        self._admission = asyncio.Lock()
        self._shutdown = None

    @property
    def closed(self):
        return self._state is State.CLOSED

    async def start(self):
        if self._state is not State.NEW:
            raise RuntimeError('already started')
        self._state = State.RUNNING
        for _ in range(self.concurrency):
            worker = asyncio.create_task(self._worker())
            self._workers.append(worker)
        return self

    async def submit(self, item):
        async with self._admission:
            if self._state is not State.RUNNING:
                raise RuntimeError('not accepting input')
            sequence = self.metrics.accepted
            await self.queue.put(Envelope(sequence, item))
            self.metrics.accepted += 1
            return sequence

    async def _worker(self):
        while True:
            envelope = await self.queue.get()
            try:
                await self._process(envelope)
            finally:
                self.queue.task_done()

    async def _process(self, envelope):
        value = envelope.payload
        try:
            for stage in self.stages:
                value = await stage.execute(value, self.metrics)
        except Exhausted as failure:
            self.dlq.record(envelope, failure)
            self.metrics.rejected += 1
        else:
            self.results.append(value)
            self.metrics.completed += 1

    async def drain(self):
        async with self._admission:
            if self._shutdown is None:
                self._state = State.CLOSING
                self._shutdown = asyncio.create_task(self._finish())
        await asyncio.shield(self._shutdown)
        return list(self.results)

    async def _finish(self):
        await self.queue.join()
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._state = State.CLOSED

    async def __aenter__(self):
        return await self.start()

    async def __aexit__(self, kind, value, traceback):
        await self.drain()
'''

PIPE_SMOKE = '''import unittest
from pipeline import Pipeline
from stage import Stage


class Single(unittest.IsolatedAsyncioTestCase):
    async def test_transform(self):
        async def double(x):
            return x * 2
        async with Pipeline([Stage('double', double)]) as stream:
            await stream.submit(3)
        self.assertEqual(stream.results, [6])
'''

PIPE_HIDDEN = '''import asyncio
import unittest
from collections import Counter
from pipeline import Pipeline
from stage import Stage


class Stream(unittest.IsolatedAsyncioTestCase):
    async def finish(self, p):
        result = await asyncio.wait_for(p.drain(), 2)
        self.assertTrue(p.closed)
        self.assertTrue(all(w.done() for w in p._workers))
        self.assertEqual(p.metrics.outstanding, 0)
        self.assertEqual(await p.drain(), result)
        with self.assertRaises(RuntimeError):
            await p.submit(None)
        return result

    async def test_pressure_and_inflight(self):
        gate = asyncio.Event()
        entered = asyncio.Event()
        tail = asyncio.Event()

        async def slow(x):
            entered.set()
            await gate.wait()
            if x == 3:
                await tail.wait()
            return x

        p = await Pipeline([Stage('slow', slow)], capacity=1).start()
        await p.submit(1)
        await asyncio.wait_for(entered.wait(), 1)
        await asyncio.wait_for(p.submit(2), 1)
        blocked = asyncio.create_task(p.submit(3))
        await asyncio.sleep(0)
        self.assertFalse(blocked.done())
        gate.set()
        await asyncio.wait_for(blocked, 1)
        closing = asyncio.create_task(p.drain())
        for _ in range(8):
            await asyncio.sleep(0)
        tail.set()
        self.assertEqual(await asyncio.wait_for(closing, 2), [1, 2, 3])
        await self.finish(p)

    async def test_retry_locality(self):
        calls = Counter()
        async def encode(x):
            return x + 10
        async def flaky(x):
            calls[x] += 1
            if x == 11 and calls[x] < 3 or x == 13:
                raise ValueError('offline')
            return x

        p = await Pipeline([Stage('enc', encode), Stage('io', flaky, 2)]).start()
        for x in range(1, 5):
            await p.submit(x)
        await asyncio.wait_for(p.queue.join(), 2)
        self.assertEqual(await self.finish(p), [11, 12, 14])
        self.assertEqual(p.metrics.stages['enc'].attempts, 4)
        self.assertEqual(p.metrics.stages['io'].retries, 4)
        letter, = p.dlq
        self.assertEqual((letter.item, letter.stage, letter.attempts), (3, 'io', 3))

    async def test_duplicate_failures(self):
        async def reject(x):
            raise ValueError('bad input')
        p = await Pipeline([Stage('check', reject)], concurrency=3).start()
        for x in [1, 1, 2, 3]:
            await p.submit(x)
        self.assertEqual(await self.finish(p), [])
        self.assertEqual(sorted(l.sequence for l in p.dlq), list(range(4)))
        self.assertEqual(p.metrics.rejected, 4)
        self.assertEqual(p.metrics.stages['check'].attempts, 4)

    async def test_parallel_shutdown(self):
        async def echo(x):
            await asyncio.sleep(0)
            return x
        p = await Pipeline([Stage('echo', echo)], capacity=2, concurrency=3).start()
        for i in range(19):
            await asyncio.wait_for(p.submit(i), 1)
        self.assertCountEqual(await self.finish(p), range(19))
'''


TRIAGE = '''#!/usr/bin/env bash
set -euo pipefail
if (( $# != 3 )); then
    echo 'usage: triage.sh LOG CONFIG SINCE' >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
exec python3 "$root/src/logparse.py" "$1" "$2" "$3"
'''

PARSER = '''import json
import sys
from collections import Counter
from datetime import datetime


def instant(text):
    return datetime.fromisoformat(text.replace('Z', '+00:00'))


def window(lines, since):
    cutoff = instant(since)
    for line in lines:
        if not line.strip():
            continue
        timestamp, status, path = line.split()
        if instant(timestamp) >= cutoff:
            yield int(status), path


def summarize(rows, threshold):
    paths = Counter()
    errors = 0
    for status, path in rows:
        paths[path] += 1
        if 500 <= status < 600:
            errors += 1
    return dict(total=sum(paths.values()), errors_5xx=errors,
                alert=errors >= threshold,
                top_path=min(paths, key=lambda p: (-paths[p], p), default=None))


def main(log, config, since):
    with open(config, encoding='utf8') as src:
        threshold = json.load(src)['error_threshold']
    with open(log, encoding='utf8') as src:
        print(json.dumps(summarize(window(src, since), threshold)))


if __name__ == '__main__':
    main(*sys.argv[1:])
'''

TRIAGE_SMOKE = '''import unittest
from src.logparse import summarize


class Counts(unittest.TestCase):
    def test_counts(self):
        result = summarize([(502, '/'), (200, '/')], 3)
        self.assertEqual(result, dict(total=2, errors_5xx=1, alert=False, top_path='/'))
'''

TRIAGE_HIDDEN = '''import json
from pathlib import Path
import subprocess
import tempfile
import unittest


class Incident(unittest.TestCase):
    def report(self, rows, threshold=2, spaces=False):
        script = Path('scripts/triage.sh').resolve()
        with tempfile.TemporaryDirectory() as d:
            log = 'node [1].log' if spaces else 'access.log'
            cfg = 'prod limits.json' if spaces else 'cfg.json'
            Path(d, log).write_text(rows)
            Path(d, cfg).write_text(json.dumps({'error_threshold': threshold}))
            out = subprocess.check_output([str(script), log, cfg, '2026-03-01T00:00:00Z'],
                                          cwd=d, text=True, timeout=4)
            return json.loads(out)

    def test_spaces(self):
        self.assertEqual(self.report('2026-03-02T00:00:00Z 200 /ok', spaces=True),
                         dict(total=1, errors_5xx=0, alert=False, top_path='/ok'))

    def test_offsets(self):
        rows = """2026-03-01T01:00:00+02:00 500 /before
2026-02-28T19:00:00-05:00 201 /equal
2026-03-01T00:00:00.001Z 599 /equal
2026-03-01T00:00:00Z 600 /edge
"""
        self.assertEqual(self.report(rows), dict(total=3, errors_5xx=1, alert=False, top_path='/equal'))

    def test_boundary_and_tie(self):
        rows = """2026-03-02T00:00:00Z 500 /z
2026-03-02T00:00:00Z 499 /a
"""
        self.assertEqual(self.report(rows, 1), dict(total=2, errors_5xx=1, alert=True, top_path='/a'))
        self.assertTrue(self.report(rows * 2, 1)['alert'])
        self.assertEqual(self.report(rows, 3)['top_path'], '/a')

    def test_empty(self):
        self.assertEqual(self.report(''), dict(total=0, errors_5xx=0, alert=False, top_path=None))
'''


CALC = '''from decimal import Decimal, ROUND_HALF_EVEN


def total(entries, places=2):
    quantum = Decimal(1).scaleb(-places)
    balance = Decimal(0)
    for entry in entries:
        amount, units = entry.split(':')
        line = Decimal(amount) * int(units)
        balance += line
    return balance.quantize(quantum, rounding=ROUND_HALF_EVEN)
'''

CLI = '''import argparse
from calc import total


def main():
    parser = argparse.ArgumentParser(description='Reconcile AMOUNT:UNITS ledger lines')
    parser.add_argument('entries', nargs='+')
    parser.add_argument('--round', type=int, choices=range(7), default=2)
    args = parser.parse_args()
    places = args.round
    print(format(total(args.entries, places), 'f'))


if __name__ == '__main__':
    main()
'''

V1_CALC = CALC.replace('entries, places=2', 'entries').replace('-places', '-2')
V1_CLI = ''.join(line for line in CLI.splitlines(True) if '--round' not in line and 'places =' not in line).replace('args.entries, places', 'args.entries')
V2_CALC = change(CALC, 'balance += line', 'balance += line.quantize(quantum, rounding=ROUND_HALF_EVEN)')
V2_CLI = change(CLI, 'places = args.round', 'places = args.round or 2')

GIT_SETUP = f'''git init -q
git config user.name 'Ledger Maintainer'
git config user.email 'ledger@example.invalid'
git config commit.gpgsign false
git add calc.py cli.py tests/test_smoke.py
git commit -qm 'v1: reconcile decimal ledger entries'
cat > calc.py <<'PY'
{V2_CALC}PY
cat > cli.py <<'PY'
{V2_CLI}PY
git add calc.py cli.py
git commit -qm 'v2: support configurable --round N precision'
'''

GIT_SMOKE = '''from decimal import Decimal
import unittest
from calc import total


class Invoice(unittest.TestCase):
    def test_total(self):
        self.assertEqual(total(['2.45:3', '0.10:-1']), Decimal('7.25'))
'''

GIT_HIDDEN = '''from decimal import Decimal
import subprocess
import sys
import unittest
from calc import total


class Reconcile(unittest.TestCase):
    def cli(self, *args):
        return subprocess.check_output([sys.executable, 'cli.py', *args], text=True, timeout=4)

    def test_v1(self):
        self.assertEqual(self.cli('0.005:1', '0.005:1'), '0.01\\n')
        self.assertEqual(total(['1.115:2', '0.004:-2', '0.004:1']), Decimal('2.23'))

    def test_whole_units(self):
        self.assertEqual(self.cli('--round', '0', '2.5:1'), '2\\n')
        self.assertEqual(self.cli('3.5:-1', '--round', '0'), '-4\\n')

    def test_custom_precision(self):
        self.assertEqual(self.cli('0.0004:1', '0.0004:1', '--round', '3'), '0.001\\n')
        self.assertEqual(self.cli('--round', '6', '1.2:2'), '2.400000\\n')
        self.assertEqual(total(['1.25:1'], 1), Decimal('1.2'))
        self.assertNotEqual(subprocess.run([sys.executable, 'cli.py', '--round', '7', '1:1']).returncode, 0)
'''


TASKS = [
    task('gen_05_py_mvcc_store', 'py_hard', '''
Repair this in-memory MVCC store. DB.begin() pins a committed snapshot for the entire
transaction. get sees its own put/delete overlay, never another transaction's pending
or later commits. First committer wins on overlapping writes (including deletes):
raise db.ConflictError, publish nothing and close the loser. Disjoint writes can
commit. Both commit and abort release snapshots. DB.gc() returns the number of
versions removed: retain every version at or after the oldest active snapshot and
the newest version visible at that snapshot per key, including tombstones. Remove
all other older versions; with no readers keep only each head. Preserve stamps(),
context managers and public APIs. Use stdlib only, leave tests intact and verify.
''', {
        'txn.py': change(TXN, 'read(key, self.snapshot)', 'read(key, self._db.clock)'),
        'versions.py': change(VERSIONS, 'return latest.stamp', 'return not latest.tombstone and latest.stamp'),
        'gc.py': change(GC, 'min(snapshots', 'max(snapshots'),
        'db.py': DB,
    }, MV_SMOKE, MV_HIDDEN, {'txn.py': TXN, 'versions.py': VERSIONS, 'gc.py': GC}),

    task('gen_06_py_async_pipeline', 'py_hard', '''
Repair the asyncio Pipeline under load. Keep bounded Queue backpressure and worker
concurrency. Stage.retries is the number of additional attempts after the first;
retry only the failing stage. Preserve successful submission order at concurrency=1.
Every exhausted submission, even a duplicate, needs its own DeadLetterQueue entry
(original item, sequence, failing stage, actual attempts and error). Keep metrics
accurate. drain() must stop admission, finish queued AND in-flight work including
retries, then shut down all workers and return results without hanging. Repeated
drain is safe; submit after close raises RuntimeError. Preserve APIs and tests,
use stdlib only and verify.
''', {
        'stage.py': change(STAGE, 'attempt > self.retries', 'attempt >= self.retries'),
        'dlq.py': change(DLQ, 'self._letters[letter.sequence]', 'self._letters[letter.stage]'),
        'metrics.py': METRICS,
        'pipeline.py': change(PIPELINE, 'await self.queue.join()', 'while not self.queue.empty():\n            await asyncio.sleep(0)'),
    }, PIPE_SMOKE, PIPE_HIDDEN, {'stage.py': STAGE, 'dlq.py': DLQ, 'pipeline.py': PIPELINE}),

    task('gen_07_bash_log_triage', 'ops', '''
Repair scripts/triage.sh <log_file> <config_file> <since_iso> and its Python parser.
Run from any working directory with literal paths (including spaces). Each nonblank
line is ISO_TIMESTAMP STATUS PATH. Include timestamps >= since_iso by instant, with
Z, fractional seconds and UTC offsets. Print one JSON object: total included rows,
errors_5xx (500..599), alert (boolean, errors_5xx >= configured error_threshold),
top_path (most frequent across all included rows, lexicographically smallest on ties,
null if empty). Use Bash and Python stdlib only. Keep fixtures and tests, verify.
''', {
        'scripts/triage.sh': change(TRIAGE, '"$1" "$2" "$3"', '$1 $2 $3'),
        'src/logparse.py': change(
            change(PARSER, 'instant(timestamp) >= cutoff', 'timestamp > since'),
            '''alert=errors >= threshold,
                top_path=min(paths, key=lambda p: (-paths[p], p), default=None)''',
            '''alert=errors > threshold,
                top_path=max(paths, key=paths.get, default=None)'''),
        'config/thresholds.json': '{"error_threshold": 2}\n',
        'data/access log.txt': '''2026-02-28T23:59:59Z 200 /health
2026-03-01T00:00:00Z 502 /sync
2026-03-01T02:01:00+02:00 500 /api
2026-03-01T00:02:00Z 204 /sync
''',
    }, TRIAGE_SMOKE, TRIAGE_HIDDEN, {'scripts/triage.sh': TRIAGE, 'src/logparse.py': PARSER}),

    task('gen_08_git_regression', 'ops', '''
Ledger totals changed after v2. Use bash to inspect git log and git diff HEAD~1 HEAD,
diagnose the regressions in calc.py and cli.py, then use surgical edit operations
on those files only. Do not reset, revert, commit or modify tests. Preserve v1's
Decimal semantics: sum signed AMOUNT:UNITS products exactly and round the final
balance once, half-even, default two places. KEEP v2's total(entries, places=2)
and --round N feature for every integer 0..6, printing exactly N fractional digits
(no decimal point at zero). Use stdlib only. Verify tests pass with python3 -m
unittest discover -s tests and exercise the CLI. Explain the regression and fix.
''', {'calc.py': V1_CALC, 'cli.py': V1_CLI}, GIT_SMOKE, GIT_HIDDEN,
         {'calc.py': CALC, 'cli.py': CLI}, setup_script=GIT_SETUP),
]
