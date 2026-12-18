# ornith-1.5-9b-pi-eval

Reproducible held-out `pi` coding-agent evaluation suites, raw matched benchmark logs, and the QSA-only LoRA training script for **[fiale-plus/Ornith-1.5-9B-pi-adapted](https://huggingface.co/fiale-plus/Ornith-1.5-9B-pi-adapted)** (`3.8 MB` drop-in `llama.cpp` GGUF LoRA + `7.5 MB` BF16 PEFT adapter for [ornith-ai/Ornith-1.5-9B](https://huggingface.co/ornith-ai/Ornith-1.5-9B), `qwen3_5` hybrid GDN architecture).

---

## Scope, Framing & Honest Boundaries

This repository exists to make every number on the model card inspectable and reproducible — **including the caveats and failure modes**:

- **What this adapter is:** A lightweight (`1.97M` trainable params = `0.021%` of weights; `r=8`, `alpha=16`, `3.8 MB` F16 GGUF LoRA) **agent-harness efficiency & multi-file reliability adapter** for the [pi](https://github.com/earendil-works/pi) coding harness (`read`, `edit`, `write`, `bash`) on consumer 8 GB GPUs.
- **What it is NOT:** It is not a claim of SOTA on SWE-bench Pro, nor does a 3.8 MB Python-trained LoRA grant a 9B Q4 model mastery of unseen compiled languages. On unseen Rust (`cargo test`) and Node.js (`node --test`) tasks within a 300s cap, both stock and adapted models scored `0/4` on hidden tests (though adapted made `2.2×` more active edits with zero regressions).
- **Attribution of inference flags vs LoRA weights:** On single-stream (`-np 1`) multi-file coding, tightening `--reasoning-budget` from `4096 → 2048` alone recovered stock `Ornith-1.5-9B` from `1/8` (`12.5%`) to `4/8` (`50.0%`). All headline comparisons below hold `--reasoning-budget 2048`, `--temp 0.6`, `--top-p 0.95`, and concurrency **100% identical** between Stock and Adapted — the only change is mounting `--lora-scaled ornith-1.5-9b-pi-lora-f16.gguf:1.0`.
- **Sample size:** `n=16` single-seed unseen multi-file repos (`8` Python multi-file + `8` cross-domain Rust/Node.js/MVCC/`asyncio`/Bash-Git), plus `n=11` short coding/audit tasks under `B=4` batching. Every single task and hidden test in `evals/` had **0% overlap** with the 80 training trajectories.

---

## Summary of Matched Results (NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB VRAM)

All runs used `llama.cpp` (`llama-server`, `Ornith-1.5-9B-Q4_K_M.gguf`, `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 --jinja --reasoning-format deepseek`). Raw per-task outputs are in [`results/`](results/).

### 1. Identically Matched 16-Task Multi-File Suite (`-np 1, T=0.6, rb=2048, effort=high`)

| Held-Out Suite | Stock `Ornith-1.5-9B` | **`+ 3.8 MB v2 LoRA`** | Exact Matched Delta | Raw JSON |
|---|---:|---:|---|---|
| **Combined 16 Unseen Multi-File Repos** | `6/16` (`37.5%`) | **`9/16` (`56.3%`)** | **+18.8 pp (`+50%` rel., paired `4–1`)** | [`eval_summary.json`](results/eval_summary.json) |
| — Deep 8 Python multi-file (`deep_01..08`) | `4/8` (`50.0%`) | **`6/8` (`75.0%`)** | **+25.0 pp (`3–1`), `-40.0%` tok/solve** | [`deep8_stock`](results/deep8_stock_np1_rb2048.json) vs [`deep8_v2`](results/deep8_v2_lora_np1_rb2048.json) |
| — Cross-Domain 8 (`gen_01..08`: Rust, Node.js, 4-file MVCC/`asyncio`, Bash/Git ops) | `2/8` (`25.0%`) | **`3/8` (`37.5%`)** | **+12.5 pp (`1–0`, zero regressions)** | [`gen8_stock`](results/gen8_stock_np1_rb2048.json) vs [`gen8_v2`](results/gen8_v2_lora_np1_rb2048.json) |
| **Tokens per Verified Solve (all 16)** | `28,009` | **`17,377`** | **`-38.0%` (`1.61×` efficiency)** | — |
| **Total Output Tokens / Wall (all 16)** | `168,054` / `4,883s` | **`156,397` / `4,538s`** | **`-6.9%` tok, `-7.1%` wall** | — |

**Per-category breakdown on Cross-Domain 8 (`gen_01..08`):**
- **Harder 4-file Python (`gen_05` MVCC, `gen_06` `asyncio` backpressure+DLQ):** Stock `0/2` → **LoRA `1/2`** (`gen_06` flipped `FAIL → PASS`, `3` edits, `0` errors).
- **Bash/Git Ops (`gen_07` log triage with spaced paths, `gen_08` real `git` regression fix):** Both `2/2`; LoRA used **`14,100` vs `16,477` tokens (`-14.4%`)** and **`357.4s` vs `411.7s` (`-54s` faster)**.
- **Unseen Rust & Node.js (`gen_01..04`, zero training examples):** Both `0/4` on hidden tests under the 300s cap (both passed smoke tests); LoRA made `12` surgical edits vs Stock `4`, with zero regressions.

### 2. Concurrent `B=4` Batching & Read-Only Audits

| Held-Out `B=4` Suite | Stock `Ornith-1.5-9B` | **`+ 3.8 MB v2 LoRA`** | Gain |
|---|---:|---:|---|
| **Deep 8-task multi-file (`B=4`, `effort=high`)** | `1/8` (`12.5%`) | **`3/8` (`37.5%`)** (`20` edits, `1` err, `0` writes) | **`3.0×` batched pass rate** |
| **Read-only code audits (4 tasks, `B=4`, `T=0.6`, `low`)** | `4/4` (`5,106` tok, `149.0s`) | **`4/4` (`1,456` tok, `55.1s`)** | **`3.5×` fewer tok, `2.7×` faster** |
| **Short 11-valid-task suite (`B=4`, `T=0.6`, `low`)** | `11/11` (`57` tr, `19,378` tok) | `10/11` (`47` tr, `16,878` tok) | `-17.5%` turns, `-12.9%` tok *(1 timeout on `code_01`; `code_06` excluded identically from both arms due to a read-only test-fixture syntax typo)* |
| **8 GB VRAM Footprint (`B=4`, 64K unified `q8_0` KV)** | `6,833 / 8,188 MiB` | **`6,887 / 8,188 MiB`** | **Virtually zero VRAM tax** |

---

## Key Finding: Freeze GDN, Adapt QSA Only (`qwen3_5`)

`Ornith-1.5-9B` uses the hybrid `qwen3_5` architecture (24 Gated DeltaNet `linear_attention` layers + 8 `full_attention` layers). Adapting GDN layers with standard LoRA defaults hurt 9B coding quality despite strong validation loss:

| Variant | Targeted Projections | Rank / Epochs | Mean `\|\|ΔW\|\|_F` (QSA / GDN) | Deep 8 (`-np 1` / `B=4`) | Short 11 (Valid) |
|---|---|---|---:|---:|---:|
| Stock (`rb=4096` / `rb=2048`) | — | — | `0 / 0` | `1/8` (`4/8` @2048) / `1/8` | `11/11` (`19.4K` tok) |
| `v1` (QSA + GDN, 3 ep) | `80` (`32` QSA + `48` GDN) | `r=16`, `3` ep (`72` steps) | `0.1814 / 0.2500` | `0/8` / `1/8` *(GDN interference)* | `8/11` *(audits `11×` shorter, coding regressed)* |
| **`v2` (QSA-Only, 1 ep)** | **`32` (`self_attn` only, GDN frozen)** | **`r=8`, `1` ep (`20` steps)** | **`0.0506 / 0.0000`** | **`6/8` (`75%`) / `3/8` (`37.5%`)** | **`10/11` (`16.9K` tok; audits `3.5×` shorter)** |

Freezing all 24 GDN layers both preserved 9B coding capability and enabled clean native export to a **3.8 MB** `llama.cpp` GGUF LoRA via `convert_lora_to_gguf.py`.

---

## Quick Reproduction

### 1. Verify all 16 held-out multi-file tasks (smoke + hidden verifiers)
```bash
# 8 Python multi-file surgical-edit repos (stdlib only)
python3 evals/deep_suite/runner.py --self-check

# 8 cross-domain repos (requires python3, cargo/rustc, node >= 20, git, bash)
python3 evals/gen_suite/runner.py --self-check \
  --batches evals/gen_suite/gen_rust_js.py evals/gen_suite/gen_hard_ops.py
```

### 2. Serve `Ornith-1.5-9B` with or without the 3.8 MB LoRA
Download `Ornith-1.5-9B-Q4_K_M.gguf` from [ornith-ai/Ornith-1.5-9B-GGUF](https://huggingface.co/ornith-ai/Ornith-1.5-9B-GGUF) and `ornith-1.5-9b-pi-lora-f16.gguf` from [fiale-plus/Ornith-1.5-9B-pi-adapted](https://huggingface.co/fiale-plus/Ornith-1.5-9B-pi-adapted), then run:
```bash
# Single-stream (-np 1, rb=2048) with 3.8 MB LoRA
./scripts/serve_llama.sh single /path/to/Ornith-1.5-9B-Q4_K_M.gguf /path/to/ornith-1.5-9b-pi-lora-f16.gguf

# Batched B=4 (rb=1536, 64K unified q8_0 KV, fits 8 GB VRAM)
./scripts/serve_llama.sh batch /path/to/Ornith-1.5-9B-Q4_K_M.gguf /path/to/ornith-1.5-9b-pi-lora-f16.gguf
```

### 3. Run the held-out `pi` benchmarks
```bash
# Deep 8 Python multi-file suite
python3 evals/deep_suite/runner.py \
  --model local/ornith-9b --effort high --runs 1 --workers 1 --timeout 300 \
  --out my_deep8.json

# Cross-domain 8-task suite (with optional Linux ACPI thermal cooldown guard)
python3 evals/gen_suite/runner.py \
  --batches evals/gen_suite/gen_rust_js.py evals/gen_suite/gen_hard_ops.py \
  --model local/ornith-9b --effort high --timeout 300 \
  --out my_gen8.json
```

### 4. Reproduce the QSA-Only LoRA Training (Single 24 GB L4 / A100)
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 training/train_qsa_lora.py \
  --base-model ornith-ai/Ornith-1.5-9B \
  --train-jsonl /path/to/train.jsonl \
  --val-jsonl /path/to/val.jsonl \
  --out-dir ./ornith_v2_out \
  --max-seq-len 12288 --rank 8 --alpha 16 --dropout 0.05 \
  --lr 4e-5 --epochs 1 --grad-accum 4 --qlora-4bit --qsa-only
```
Then export to native `llama.cpp` F16 GGUF LoRA (`3.8 MB`) via `./training/export_gguf_lora.sh`.

---

## Repository Layout
```
├── evals/
│   ├── deep_suite/         # 8 unseen 3-file Python surgical-edit repos + hidden tests
│   ├── gen_suite/          # 8 unseen cross-domain tasks (Rust, Node.js, MVCC/asyncio, Bash/Git)
│   └── short_suite/        # 11 valid short coding + 4 read-only code audit tasks
├── results/                # Sanitized raw JSON logs for every matched Stock vs LoRA arm
├── training/               # QSA-only NF4/BF16 sliced-CE trainer + GGUF LoRA export + pi wire schema
├── scripts/                # llama-server launcher for 8 GB GPUs (single & B=4 modes)
├── ATTRIBUTION.md          # Full MIT / Apache-2.0 provenance chain
└── LICENSE                 # MIT
```

## License & Attribution
MIT License. See [ATTRIBUTION.md](ATTRIBUTION.md) for upstream base model (`ornith-ai/Ornith-1.5-9B`, MIT) and Apache-2.0 local teacher attribution (`Qwen/Qwen4-35B-A3B` + `harness-hub/Qwen4-35B-A3B-pi-adapted`).
