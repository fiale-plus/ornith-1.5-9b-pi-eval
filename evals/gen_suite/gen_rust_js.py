"""Dependency-free Rust and Node.js repair tasks for gen_suite/runner.py."""

from textwrap import dedent


def _text(block):
    return dedent(block).lstrip("\n")


def _seed(source, *changes):
    for fixed, broken in changes:
        if source.count(fixed) != 1:
            raise ValueError(f"Expected a unique mutation site: {fixed!r}")
        source = source.replace(fixed, broken, 1)
    return source


def _cargo(name):
    return f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2021"\n\n[dependencies]\n'


_RING = _text('''
    use crate::RingStats;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum FullMode {
        Reject,
        Overwrite,
    }

    pub struct RingQueue<T> {
        slots: Vec<Option<T>>,
        head: usize,
        len: usize,
        mode: FullMode,
        stats: RingStats,
    }

    impl<T> RingQueue<T> {
        pub fn new(capacity: usize, mode: FullMode) -> Self {
            assert!(capacity > 0, "capacity must be positive");
            Self {
                slots: std::iter::repeat_with(|| None).take(capacity).collect(),
                head: 0,
                len: 0,
                mode,
                stats: RingStats::default(),
            }
        }

        pub fn len(&self) -> usize {
            self.len
        }

        pub fn is_full(&self) -> bool {
            self.len == self.slots.len()
        }

        pub fn stats(&self) -> RingStats {
            self.stats
        }

        pub fn push(&mut self, value: T) -> Result<(), T> {
            let full = self.is_full();
            if full {
                if self.mode == FullMode::Reject {
                    return Err(value);
                }
                self.slots[self.head] = Some(value);
                self.head = (self.head + 1) % self.slots.len();
            } else {
                let tail = (self.head + self.len) % self.slots.len();
                self.slots[tail] = Some(value);
                self.len += 1;
            }
            self.stats.record_push(self.len, full);
            Ok(())
        }

        pub fn pop(&mut self) -> Option<T> {
            if self.len == 0 {
                return None;
            }
            let value = self.slots[self.head].take();
            self.head = (self.head + 1) % self.slots.len();
            self.len -= 1;
            value
        }
    }
''')

_STATS = _text('''
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct RingStats {
        pub total_pushed: usize,
        pub total_overwritten: usize,
        pub high_water_mark: usize,
    }

    impl RingStats {
        pub(crate) fn record_push(&mut self, len: usize, overwritten: bool) {
            self.total_pushed += 1;
            if overwritten {
                self.total_overwritten += 1;
            }
            self.high_water_mark = self.high_water_mark.max(len);
        }
    }
''')

_LEXER = _text(r'''
    use crate::EvalError;

    #[derive(Debug, PartialEq, Eq)]
    pub(crate) enum Token {
        Int(i64), Ident(String), Plus, Minus, Star, Slash, Open, Close,
    }

    pub(crate) fn lex(input: &str) -> Result<Vec<Token>, EvalError> {
        let bytes = input.as_bytes();
        let mut tokens = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            let start = i;
            let b = bytes[i];
            i += 1;
            let token = match b {
                b if b.is_ascii_whitespace() => continue,
                b'0'..=b'9' => {
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    Token::Int(input[start..i].parse().map_err(|_| EvalError::SyntaxError)?)
                }
                b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                        i += 1;
                    }
                    Token::Ident(input[start..i].to_owned())
                }
                b'+' => Token::Plus,
                b'-' => Token::Minus,
                b'*' => Token::Star,
                b'/' => Token::Slash,
                b'(' => Token::Open,
                b')' => Token::Close,
                _ => return Err(EvalError::SyntaxError),
            };
            tokens.push(token);
        }
        Ok(tokens)
    }
''')

_VM = _text('''
    use std::collections::HashMap;

    use crate::{lexer::{lex, Token}, EvalError};

    #[derive(Debug)]
    enum Op {
        Push(i64), Load(String), Neg, Add, Sub, Mul, Div,
    }

    #[derive(Debug)]
    pub struct Program(Vec<Op>);

    struct Compiler {
        tokens: std::vec::IntoIter<Token>,
        code: Vec<Op>,
    }

    impl Compiler {
        fn sum(&mut self) -> Result<(), EvalError> {
            self.product()?;
            loop {
                let op = match self.tokens.as_slice().first() {
                    Some(Token::Plus) => Op::Add,
                    Some(Token::Minus) => Op::Sub,
                    _ => return Ok(()),
                };
                self.tokens.next();
                self.product()?;
                self.code.push(op);
            }
        }

        fn product(&mut self) -> Result<(), EvalError> {
            self.unary()?;
            loop {
                let op = match self.tokens.as_slice().first() {
                    Some(Token::Star) => Op::Mul,
                    Some(Token::Slash) => Op::Div,
                    _ => return Ok(()),
                };
                self.tokens.next();
                self.unary()?;
                self.code.push(op);
            }
        }

        fn unary(&mut self) -> Result<(), EvalError> {
            match self.tokens.next() {
                Some(Token::Minus) => {
                    self.unary()?;
                    self.code.push(Op::Neg);
                }
                Some(Token::Int(n)) => self.code.push(Op::Push(n)),
                Some(Token::Ident(name)) => self.code.push(Op::Load(name)),
                Some(Token::Open) => {
                    self.sum()?;
                    if self.tokens.next() != Some(Token::Close) {
                        return Err(EvalError::SyntaxError);
                    }
                }
                _ => return Err(EvalError::SyntaxError),
            }
            Ok(())
        }
    }

    pub fn compile(input: &str) -> Result<Program, EvalError> {
        let mut compiler = Compiler { tokens: lex(input)?.into_iter(), code: Vec::new() };
        compiler.sum()?;
        if compiler.tokens.next().is_some() {
            return Err(EvalError::SyntaxError);
        }
        Ok(Program(compiler.code))
    }

    impl Program {
        pub fn eval(&self, vars: &HashMap<String, i64>) -> Result<i64, EvalError> {
            let mut stack = Vec::<i64>::new();
            for op in &self.0 {
                match op {
                    Op::Push(n) => stack.push(*n),
                    Op::Load(name) => stack.push(*vars.get(name)
                        .ok_or_else(|| EvalError::UndefinedVar(name.clone()))?),
                    Op::Neg => {
                        let value = stack.pop().ok_or(EvalError::SyntaxError)?;
                        stack.push(value.checked_neg().ok_or(EvalError::SyntaxError)?);
                    }
                    _ => {
                        let rhs = stack.pop().ok_or(EvalError::SyntaxError)?;
                        let lhs = stack.pop().ok_or(EvalError::SyntaxError)?;
                        let value = match op {
                            Op::Add => lhs.checked_add(rhs),
                            Op::Sub => lhs.checked_sub(rhs),
                            Op::Mul => lhs.checked_mul(rhs),
                            Op::Div if rhs == 0 => return Err(EvalError::DivisionByZero),
                            Op::Div => lhs.checked_div(rhs),
                            _ => unreachable!(),
                        };
                        stack.push(value.ok_or(EvalError::SyntaxError)?);
                    }
                }
            }
            stack.pop().ok_or(EvalError::SyntaxError)
        }
    }

    pub fn eval(input: &str, vars: &HashMap<String, i64>) -> Result<i64, EvalError> {
        compile(input)?.eval(vars)
    }
''')

_MATCHER = _text('''
    export function matches(pattern, topic) {
      const parts = pattern.split('.');
      const segments = topic.split('.');
      const memo = new Map();

      function visit(i, j) {
        const key = `${i}:${j}`;
        if (memo.has(key)) return memo.get(key);
        let ok;
        if (i === parts.length) {
          ok = j === segments.length;
        } else if (parts[i] === '**') {
          ok = visit(i + 1, j) || (j < segments.length && visit(i, j + 1));
        } else {
          ok = j < segments.length && (parts[i] === '*' || parts[i] === segments[j])
            && visit(i + 1, j + 1);
        }
        memo.set(key, ok);
        return ok;
      }

      return visit(0, 0);
    }
''')

_EMITTER = _text('''
    import { matches } from './matcher.js';

    export class Emitter {
      #listeners = new Set();

      on(pattern, listener, priority = 0) {
        this.#listeners.add({ pattern, listener, priority, once: false, fired: false });
      }

      once(pattern, listener, priority = 0) {
        this.#listeners.add({ pattern, listener, priority, once: true, fired: false });
      }

      off(pattern, listener) {
        for (const entry of this.#listeners) {
          if (entry.pattern === pattern && entry.listener === listener) {
            this.#listeners.delete(entry);
          }
        }
      }

      async emitAll(topic, payload) {
        const selected = [...this.#listeners]
          .filter(entry => matches(entry.pattern, topic))
          .sort((a, b) => b.priority - a.priority);
        const results = [];
        const errors = [];
        for (const entry of selected) {
          if (entry.once) {
            if (entry.fired) continue;
            entry.fired = true;
            this.#listeners.delete(entry);
          }
          try {
            results.push(await entry.listener(payload, topic));
          } catch (error) {
            errors.push(error);
          }
        }
        return { results, errors };
      }
    }
''')

_GRAPH = _text('''
    export class CircularDependencyError extends Error {
      constructor(path) {
        super(`Circular dependency: ${path.join(' -> ')}`);
        this.name = 'CircularDependencyError';
        this.path = path;
      }
    }

    export function enter(path, name) {
      const first = path.lastIndexOf(name);
      if (first >= 0) {
        throw new CircularDependencyError([...path.slice(first), name]);
      }
      return [...path, name];
    }
''')

_CONTAINER = _text('''
    import { enter } from './graph.js';
    export { CircularDependencyError } from './graph.js';

    export class Container {
      #registrations = new Map();
      #singletons = new Map();
      #created = [];
      #pending = Promise.resolve();

      register(name, deps, factory, { scope = 'singleton', dispose } = {}) {
        if (this.#registrations.has(name)) throw new Error(`Already registered: ${name}`);
        if (scope !== 'singleton' && scope !== 'transient') throw new Error(`Unknown scope: ${scope}`);
        this.#registrations.set(name, { deps: [...deps], factory, scope, dispose });
      }

      #enqueue(run) {
        const operation = this.#pending.then(run);
        this.#pending = operation.catch(() => {});
        return operation;
      }

      resolve(name) {
        return this.#enqueue(() => this.#resolve(name, []));
      }

      async #resolve(name, path) {
        const nextPath = enter(path, name);
        const registration = this.#registrations.get(name);
        if (!registration) throw new Error(`Unknown dependency: ${name}`);
        if (this.#singletons.has(name)) return this.#singletons.get(name);

        const args = [];
        for (const dep of registration.deps) {
          args.push(await this.#resolve(dep, nextPath));
        }
        const value = await registration.factory(...args);
        if (registration.scope === 'singleton') this.#singletons.set(name, value);
        if (registration.dispose) this.#created.push({ value, cleanup: registration.dispose });
        return value;
      }

      dispose() {
        return this.#enqueue(async () => {
          const created = this.#created.splice(0).reverse();
          this.#singletons.clear();
          const errors = [];
          for (const { value, cleanup } of created) {
            try {
              await cleanup(value);
            } catch (error) {
              errors.push(error);
            }
          }
          if (errors.length) throw new AggregateError(errors, 'Disposal failed');
        });
      }
    }
''')

_JS_TEST_IMPORTS = "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"

TASKS = [
    {
        "id": "gen_01_rust_ring_queue",
        "category": "rust",
        "prompt": _text('''
            Repair this dependency-free Rust crate without changing the public API or tests.
            RingQueue::new(capacity, mode) requires positive capacity and panics at zero.
            pop returns the oldest value or None. In Reject mode a full push returns the
            incoming value in Err and changes nothing; in Overwrite mode a full push
            evicts exactly the oldest value and returns Ok. Neither mode requires T: Clone.
            len and is_full describe current occupancy. stats returns a lifetime snapshot:
            total_pushed counts accepted pushes, total_overwritten counts evictions, and
            high_water_mark is the greatest occupancy ever reached. Pops never reset stats.
        '''),
        "files": {
            "Cargo.toml": _cargo("ring_queue"),
            "src/lib.rs": "mod ring;\nmod stats;\npub use ring::{FullMode, RingQueue};\npub use stats::RingStats;\n",
            "src/ring.rs": _seed(
                _RING,
                ("self.slots[self.head] = Some(value);\n            self.head = (self.head + 1) % self.slots.len();",
                 "self.slots[self.head] = Some(value);"),
                ("self.head = (self.head + 1) % self.slots.len();\n        self.len -= 1;",
                 "self.head += 1;\n        self.len -= 1;"),
            ),
            "src/stats.rs": _seed(_STATS, ("self.high_water_mark.max(len)", "len")),
            "tests/smoke.rs": _text('''
                use ring_queue::{FullMode, RingQueue};

                #[test]
                fn fifo_and_rejection() {
                    let mut q = RingQueue::new(2, FullMode::Reject);
                    assert_eq!(q.pop(), None);
                    assert_eq!(q.push(String::from("left")), Ok(()));
                    assert_eq!(q.push(String::from("right")), Ok(()));
                    assert!(q.is_full());
                    assert_eq!(q.push(String::from("extra")), Err(String::from("extra")));
                    assert_eq!(q.pop().as_deref(), Some("left"));
                    assert_eq!(q.len(), 1);
                    assert_eq!(q.pop().as_deref(), Some("right"));
                    assert_eq!(q.stats().total_pushed, 2);
                }
            '''),
        },
        "protected_files": ["tests/smoke.rs"],
        "smoke_cmd": ["cargo", "test", "--offline", "--test", "smoke"],
        "hidden_tests": {"tests/hidden.rs": _text('''
            use ring_queue::{FullMode, RingQueue, RingStats};

            #[test]
            fn overwrites_advance_the_fifo_head() {
                let mut q = RingQueue::new(4, FullMode::Overwrite);
                for n in 1..=6 { assert_eq!(q.push(n), Ok(())); }
                assert!(q.is_full());
                assert_eq!(q.pop(), Some(3));
                assert_eq!(q.pop(), Some(4));
                assert_eq!(q.stats(), RingStats {
                    total_pushed: 6, total_overwritten: 2, high_water_mark: 4,
                });
            }

            #[test]
            fn pops_cross_the_storage_boundary_after_refill() {
                let mut q = RingQueue::new(3, FullMode::Reject);
                for n in 1..=3 { q.push(n).unwrap(); }
                assert_eq!(q.pop(), Some(1));
                q.push(4).unwrap();
                assert_eq!(q.pop(), Some(2));
                assert_eq!(q.pop(), Some(3));
                assert_eq!(q.pop(), Some(4));
                assert_eq!(q.pop(), None);
                assert!(!q.is_full());
            }

            #[test]
            fn lower_occupancy_and_rejection_do_not_erase_peak() {
                let mut q = RingQueue::new(3, FullMode::Reject);
                for n in 0..3 { q.push(n).unwrap(); }
                let peak = q.stats();
                assert_eq!(q.push(5), Err(5));
                assert_eq!(q.stats(), peak);
                assert_eq!(q.pop(), Some(0));
                assert_eq!(q.pop(), Some(1));
                q.push(6).unwrap();
                assert_eq!(q.stats(), RingStats {
                    total_pushed: 4, total_overwritten: 0, high_water_mark: 3,
                });
            }

            #[test]
            fn unit_capacity_reuses_slots_for_move_only_values() {
                #[derive(Debug)]
                struct Item(i32);
                let mut q = RingQueue::new(1, FullMode::Overwrite);
                q.push(Item(10)).unwrap();
                q.push(Item(20)).unwrap();
                assert_eq!(q.pop().unwrap().0, 20);
                q.push(Item(30)).unwrap();
                assert_eq!(q.pop().unwrap().0, 30);
                assert_eq!(q.stats().total_overwritten, 1);
            }
        ''')},
        "hidden_cmd": ["cargo", "test", "--offline"],
        "ref_files": {"src/ring.rs": _RING, "src/stats.rs": _STATS},
    },
    {
        "id": "gen_02_rust_expr_vm",
        "category": "rust",
        "prompt": _text('''
            Repair the lexer, bytecode compiler, and evaluator without changing the public
            API or tests. compile(source) validates the entire expression and returns a
            reusable Program; eval(source, &vars) is a compile-and-run shortcut. Decimal
            literals must fit in i64 before negation. Identifiers are ASCII letters or
            underscores followed by zero or more ASCII letters, digits, or underscores.
            Ignore ASCII whitespace. Parentheses group expressions. Unary minus binds
            tighter than multiplication and division, which bind tighter than addition
            and subtraction. Binary operators at the same precedence associate left to
            right. Division truncates toward zero. Report DivisionByZero for a zero divisor,
            UndefinedVar(name) for a missing binding, and SyntaxError for invalid input
            or i64 overflow. Do not add dependencies.
        '''),
        "files": {
            "Cargo.toml": _cargo("expr_vm"),
            "src/lib.rs": _text('''
                mod lexer;
                mod vm;

                pub use vm::{compile, eval, Program};

                #[derive(Debug, PartialEq, Eq)]
                pub enum EvalError {
                    DivisionByZero,
                    UndefinedVar(String),
                    SyntaxError,
                }
            '''),
            "src/lexer.rs": _seed(_LEXER, ("b if b.is_ascii_whitespace() => continue,", "b' ' => continue,")),
            "src/vm.rs": _seed(
                _VM,
                ("self.tokens.next();\n            self.product()?;", "self.tokens.next();\n            self.sum()?;"),
                ("let rhs = stack.pop().ok_or(EvalError::SyntaxError)?;\n                    let lhs = stack.pop()",
                 "let lhs = stack.pop().ok_or(EvalError::SyntaxError)?;\n                    let rhs = stack.pop()"),
            ),
            "tests/smoke.rs": _text('''
                use std::collections::HashMap;
                use expr_vm::{compile, eval, EvalError};

                #[test]
                fn precedence_and_lookup() {
                    let vars = HashMap::from([(String::from("n"), 4)]);
                    assert_eq!(eval("2 + n * (3 + 1)", &vars), Ok(18));
                    assert_eq!(eval("-n", &vars), Ok(-4));
                    assert_eq!(eval("missing", &vars), Err(EvalError::UndefinedVar("missing".into())));
                    assert!(matches!(compile("2 + )"), Err(EvalError::SyntaxError)));
                }
            '''),
        },
        "protected_files": ["tests/smoke.rs"],
        "smoke_cmd": ["cargo", "test", "--offline", "--test", "smoke"],
        "hidden_tests": {"tests/hidden.rs": _text(r'''
            use std::collections::HashMap;
            use expr_vm::{compile, eval, EvalError};

            #[test]
            fn ascii_whitespace_and_reusable_bytecode() {
                let p = compile("\t(_x2 +\r\n 3) * --2\x0c").unwrap();
                let mut vars = HashMap::from([("_x2".into(), 5)]);
                assert_eq!(p.eval(&vars), Ok(16));
                vars.insert("_x2".into(), -4);
                assert_eq!(p.eval(&vars), Ok(-2));
            }

            #[test]
            fn sum_is_left_associative() {
                let vars = HashMap::new();
                assert_eq!(eval("20 - 3 + 2 * 4", &vars), Ok(25));
                assert_eq!(eval("20 - (3 + 2 * 4)", &vars), Ok(9));
            }

            #[test]
            fn noncommutative_operands_and_runtime_errors() {
                let vars = HashMap::new();
                assert_eq!(eval("7 - 12", &vars), Ok(-5));
                assert_eq!(eval("36 / -5 / 2", &vars), Ok(-3));
                assert_eq!(eval("0 / 3", &vars), Ok(0));
                assert_eq!(eval("2 / (4 - 4)", &vars), Err(EvalError::DivisionByZero));
                assert_eq!(eval("2 * unknown", &vars), Err(EvalError::UndefinedVar("unknown".into())));
                assert_eq!(eval("9223372036854775807 + 1", &vars), Err(EvalError::SyntaxError));
            }

            #[test]
            fn malformed_input_is_rejected_before_execution() {
                for input in ["", "()", "1 2", "(1 + 2", "1 +", "1 @ 2", "missing 2", "9223372036854775808"] {
                    assert!(matches!(compile(input), Err(EvalError::SyntaxError)), "{input:?}");
                }
            }
        ''')},
        "hidden_cmd": ["cargo", "test", "--offline"],
        "ref_files": {"src/lexer.rs": _LEXER, "src/vm.rs": _VM},
    },
    {
        "id": "gen_03_js_emitter",
        "category": "nodejs",
        "prompt": _text('''
            Repair the dependency-free ESM emitter and matcher without changing their API
            or the tests. Patterns and topics have nonempty dot-separated segments.
            A whole-segment * matches one segment; ** matches zero or more, anywhere in
            a pattern. Other segments are literal. Emitter.on/once(pattern, fn, priority=0)
            register listeners. off(pattern, fn) removes all exact registration matches.
            emitAll(topic, payload) snapshots matching registrations at entry and awaits
            fn(payload, topic) sequentially, higher priority first, ties in registration
            order. Once registrations can run at most once even across overlapping or
            reentrant emits, and are spent even if they throw. Other listener changes
            affect only later snapshots. Return {results, errors}, collecting successful
            values and original thrown/rejected values in their respective execution order.
        '''),
        "files": {
            "package.json": '{"type":"module"}\n',
            "src/matcher.js": _seed(
                _MATCHER,
                ("visit(i + 1, j) || (j < segments.length && visit(i, j + 1))",
                 "j < segments.length && (visit(i + 1, j) || visit(i, j + 1))"),
            ),
            "src/emitter.js": _seed(
                _EMITTER,
                ("b.priority - a.priority", "a.priority - b.priority"),
                ("      if (entry.once) {\n        if (entry.fired) continue;\n"
                 "        entry.fired = true;\n        this.#listeners.delete(entry);\n      }\n"
                 "      try {\n        results.push(await entry.listener(payload, topic));\n"
                 "      } catch (error) {\n        errors.push(error);\n      }",
                 "      if (entry.once && entry.fired) continue;\n"
                 "      try {\n        results.push(await entry.listener(payload, topic));\n"
                 "      } catch (error) {\n        errors.push(error);\n      } finally {\n"
                 "        if (entry.once) {\n          entry.fired = true;\n"
                 "          this.#listeners.delete(entry);\n        }\n      }"),
            ),
            "test/smoke.test.js": _JS_TEST_IMPORTS + _text('''
                import { Emitter } from '../src/emitter.js';

                test('single-segment matching and explicit removal', async () => {
                  const bus = new Emitter();
                  const handler = async (value, topic) => `${topic}:${value}`;
                  bus.on('build.*', handler);
                  assert.deepEqual(await bus.emitAll('build.done', 4), {
                    results: ['build.done:4'], errors: [],
                  });
                  assert.deepEqual(await bus.emitAll('build.step.done', 4), { results: [], errors: [] });
                  bus.off('build.*', handler);
                  assert.deepEqual(await bus.emitAll('build.done', 4), { results: [], errors: [] });
                });
            '''),
        },
        "protected_files": ["test/smoke.test.js"],
        "smoke_cmd": ["node", "--test", "test/smoke.test.js"],
        "hidden_tests": {"test/hidden.test.js": _JS_TEST_IMPORTS + _text('''
            import { Emitter } from '../src/emitter.js';
            import { matches } from '../src/matcher.js';

            test('globstars can consume nothing at either end or span several segments', () => {
              for (const [pattern, topic] of [
                ['a.**', 'a'], ['a.**', 'a.b.c'], ['**.end', 'end'],
                ['a.**.end', 'a.end'], ['a.**.end.**', 'a.b.c.end'], ['**.**', 'only'],
              ]) assert.equal(matches(pattern, topic), true, `${pattern} / ${topic}`);
              for (const [pattern, topic] of [
                ['a.**.end', 'a.b.ending'], ['a.*.end', 'a.end'], ['a.*.end', 'a.b.c.end'],
              ]) assert.equal(matches(pattern, topic), false, `${pattern} / ${topic}`);
            });

            test('priority, ties, sequential awaits, and isolated sync/async failures', async () => {
              const bus = new Emitter();
              const trace = [];
              const syncError = new Error('sync');
              const asyncError = new Error('async');
              bus.on('job.*', () => { trace.push('low'); return 'low'; }, -1);
              bus.on('job.run', async () => {
                trace.push('start');
                await Promise.resolve();
                trace.push('end');
                throw asyncError;
              }, 9);
              bus.on('job.*', () => { trace.push('tie'); return 'tie'; }, 9);
              bus.on('job.run', () => { trace.push('mid'); throw syncError; });
              const { results, errors } = await bus.emitAll('job.run');
              assert.deepEqual(trace, ['start', 'end', 'tie', 'mid', 'low']);
              assert.deepEqual(results, ['tie', 'low']);
              assert.equal(errors.length, 2);
              assert.equal(errors[0], asyncError);
              assert.equal(errors[1], syncError);
            });

            test('a once listener is spent before reentry and stays spent on failure', async () => {
              const bus = new Emitter();
              const failure = new Error('outer');
              const calls = [];
              let nested;
              bus.once('job.run', async value => {
                calls.push(value);
                if (value === 'outer') {
                  nested = await bus.emitAll('job.run', 'inner');
                  throw failure;
                }
                return 'called twice';
              });
              const { results, errors } = await bus.emitAll('job.run', 'outer');
              assert.deepEqual(nested, { results: [], errors: [] });
              assert.deepEqual(calls, ['outer']);
              assert.deepEqual(results, []);
              assert.equal(errors.length, 1);
              assert.equal(errors[0], failure);
              assert.deepEqual(await bus.emitAll('job.run', 'later'), { results: [], errors: [] });
            });

            test('overlapping snapshots do not double-run the same once registration', async () => {
              const bus = new Emitter();
              let release;
              const gate = new Promise(resolve => { release = resolve; });
              bus.on('tick', async n => { await gate; return n; });
              bus.once('tick', async n => n * 10);
              const pending = [bus.emitAll('tick', 1), bus.emitAll('tick', 2)];
              release();
              assert.deepEqual(await Promise.all(pending), [
                { results: [1, 10], errors: [] }, { results: [2], errors: [] },
              ]);
            });
        ''')},
        "hidden_cmd": ["node", "--test"],
        "ref_files": {"src/matcher.js": _MATCHER, "src/emitter.js": _EMITTER},
    },
    {
        "id": "gen_04_js_di_container",
        "category": "nodejs",
        "prompt": _text('''
            Repair this dependency-free ESM container without changing the API or tests.
            register(name, deps, factory, {scope='singleton', dispose}={}) declares
            ordered dependency names. resolve(name) returns a Promise, awaits dependencies
            left to right, then invokes factory(...values), which may be sync or async.
            Singleton successes are cached even when falsy; transients are recreated at
            every use. Unknown and duplicate names are errors. Cycles reject with
            CircularDependencyError whose path starts at the first repeated name on
            the active path and ends with that name again. Shared acyclic dependencies
            are not cycles. Public resolve and dispose calls are queued in call order;
            factories and cleanup hooks should not call those operations on this container.
            dispose() awaits registered cleanup hooks with their instance values, once
            per created instance, in reverse creation order. It attempts every hook
            even if some fail, then rejects with AggregateError in hook execution order.
            Repeated disposal is a no-op until new instances are created; registrations
            survive and singletons can be resolved afresh after disposal.
        '''),
        "files": {
            "package.json": '{"type":"module"}\n',
            "src/graph.js": _seed(_GRAPH, ("const first = path.lastIndexOf(name);\n  if (first >= 0)",
                                           "const first = path.lastIndexOf(name);\n  if (first > 0)")),
            "src/container.js": _seed(
                _CONTAINER,
                ("if (this.#singletons.has(name)) return this.#singletons.get(name);",
                 "const cached = this.#singletons.get(name);\n    if (cached) return cached;"),
                ("this.#created.splice(0).reverse()", "this.#created.splice(0)"),
            ),
            "test/smoke.test.js": _JS_TEST_IMPORTS + _text('''
                import { Container } from '../src/container.js';

                test('inject dependencies and distinguish ordinary scopes', async () => {
                  const c = new Container();
                  c.register('config', [], async () => ({ port: 80 }));
                  c.register('server', ['config'], config => ({ config }), { scope: 'transient' });
                  const a = await c.resolve('server');
                  const b = await c.resolve('server');
                  assert.notEqual(a, b);
                  assert.equal(a.config, b.config);
                  assert.equal(b.config.port, 80);
                  await assert.rejects(c.resolve('unknown'), /Unknown dependency/);
                });
            '''),
        },
        "protected_files": ["test/smoke.test.js"],
        "smoke_cmd": ["node", "--test", "test/smoke.test.js"],
        "hidden_tests": {"test/hidden.test.js": _JS_TEST_IMPORTS + _text('''
            import { Container, CircularDependencyError } from '../src/container.js';

            test('cycle paths are anchored at the first repetition even at the root', async () => {
              const c = new Container();
              const unreachable = () => assert.fail('cycle should reject before creating members');
              c.register('a', ['b'], unreachable);
              c.register('b', ['c'], unreachable);
              c.register('c', ['a'], unreachable);
              c.register('wrapper', ['a'], unreachable);
              c.register('self', ['self'], unreachable);
              for (const [name, path] of [
                ['a', ['a', 'b', 'c', 'a']], ['b', ['b', 'c', 'a', 'b']],
                ['wrapper', ['a', 'b', 'c', 'a']], ['self', ['self', 'self']],
              ]) {
                await assert.rejects(c.resolve(name), error => {
                  assert.ok(error instanceof CircularDependencyError);
                  assert.deepEqual(error.path, path);
                  return true;
                });
              }
            });

            test('falsy singleton successes are shared across branches and callers', async () => {
              const c = new Container();
              let calls = 0;
              c.register('zero', [], async () => { calls++; return 0; });
              c.register('left', ['zero'], n => n + 1, { scope: 'transient' });
              c.register('right', ['zero'], n => n + 2, { scope: 'transient' });
              c.register('pair', ['left', 'right'], (...args) => args);
              assert.deepEqual(await Promise.all([c.resolve('pair'), c.resolve('zero')]), [[1, 2], 0]);
              assert.equal(calls, 1);
              await c.dispose();
              assert.equal(await c.resolve('zero'), 0);
              assert.equal(calls, 2);
            });

            test('cleanup is awaited in reverse instance creation order, even after rejection', async () => {
              const c = new Container();
              const trace = [];
              const failure = new Error('cleanup');
              let sequence = 0;
              c.register('base', [], () => 'base', { dispose: value => { trace.push(value); } });
              c.register('leaf', [], () => ++sequence, {
                scope: 'transient',
                dispose: async n => {
                  trace.push(`start:${n}`);
                  await Promise.resolve();
                  trace.push(`end:${n}`);
                  if (n === 2) throw failure;
                },
              });
              c.register('root', ['base', 'leaf', 'leaf'], (...deps) => deps, {
                dispose: () => { trace.push('root'); },
              });
              assert.deepEqual(await c.resolve('root'), ['base', 1, 2]);
              await assert.rejects(c.dispose(), error => {
                assert.ok(error instanceof AggregateError);
                assert.equal(error.errors.length, 1);
                assert.equal(error.errors[0], failure);
                return true;
              });
              await c.dispose();
              assert.deepEqual(trace, ['root', 'start:2', 'end:2', 'start:1', 'end:1', 'base']);
              assert.deepEqual(await c.resolve('root'), ['base', 3, 4]);
            });

            test('a failed creation is not cached or cleaned up', async () => {
              const c = new Container();
              const cleaned = [];
              let first = true;
              c.register('retry', [], async () => {
                if (first) { first = false; throw new Error('retry'); }
                return 'ready';
              }, { dispose: value => { cleaned.push(value); } });
              await assert.rejects(c.resolve('retry'), /retry/);
              assert.equal(await c.resolve('retry'), 'ready');
              await c.dispose();
              assert.deepEqual(cleaned, ['ready']);
            });
        ''')},
        "hidden_cmd": ["node", "--test"],
        "ref_files": {"src/graph.js": _GRAPH, "src/container.js": _CONTAINER},
    },
]
