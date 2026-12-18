#!/usr/bin/env python3
"""BF16 / NF4-QLoRA SFT trainer for Ornith-1.5-9B-pi (qwen3_5) on single 24 GB+ CUDA GPUs.

Supports both the released QSA-only recipe (--qsa-only) and the hybrid GDN+QSA ablation:
- Explicit Qwen3_5ForConditionalGeneration, BF16 / 4-bit NF4, gradient checkpointing, use_cache=False
- --qsa-only (released v2): targets ONLY the 32 full-attention self_attn.{q,k,v,o}_proj projections
  (all 24 Gated DeltaNet linear_attention layers, vision tower, embeddings, LM head, and MLP frozen)
- Default (v1 ablation): 80 text projections (32 QSA + 48 GDN in_proj_qkv/out_proj)
- Assistant-only loss masking (-100 on system/user/tool_response, supervised on
  assistant <think>, text, <tool_call>, and <|im_end|>) with 512-token chunked CE
- Rejects >max_seq_len trajectories cleanly (no mid-trajectory truncation)
"""

import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


def load_jsonl(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def build_supervised_example(tokenizer, rec: dict, max_seq_len: int):
    """Tokenize full conversation with Ornith's native chat template and build exact assistant-only labels."""
    messages = rec["messages"]
    tools = rec.get("tools") or []

    full_text = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=False
    )
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if len(full_ids) > max_seq_len:
        return None, len(full_ids)

    labels = [-100] * len(full_ids)

    # Locate exact assistant spans using Ornith's exact chat_template boundaries:
    # `<|im_start|>assistant\n` ... `<|im_end|>\n`
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    asst_prefix_ids = tokenizer("assistant\n", add_special_tokens=False)["input_ids"]

    i = 0
    n = len(full_ids)
    supervised_spans = 0
    while i < n:
        if full_ids[i] == im_start_id:
            p_end = i + 1 + len(asst_prefix_ids)
            if p_end <= n and full_ids[i + 1 : p_end] == asst_prefix_ids:
                # Find matching <|im_end|>
                j = p_end
                while j < n and full_ids[j] != im_end_id:
                    j += 1
                # Supervise from first generated token after `assistant\n` through `<|im_end|>` inclusive
                end_incl = min(j + 1, n)
                for k in range(p_end, end_incl):
                    labels[k] = full_ids[k]
                supervised_spans += 1
                i = end_incl
                continue
        i += 1

    expected_asst = sum(1 for m in messages if m.get("role") == "assistant")
    if supervised_spans != expected_asst or supervised_spans == 0:
        raise ValueError(
            f"Mask mismatch on {rec.get('task_id')}: found {supervised_spans} spans vs {expected_asst} assistant msgs"
        )

    sup_tokens = sum(1 for x in labels if x != -100)
    return {
        "task_id": rec.get("task_id", ""),
        "input_ids": full_ids,
        "labels": labels,
        "seq_len": len(full_ids),
        "sup_tokens": sup_tokens,
    }, len(full_ids)


def verify_masks(tokenizer, samples, n_check=3):
    print(f"=== DECODE-CHECKING {min(n_check, len(samples))} ASSISTANT MASKS ===", flush=True)
    for ex in samples[:n_check]:
        ids = ex["input_ids"]
        lbl = ex["labels"]
        sup = [t for t, y in zip(ids, lbl) if y != -100]
        masked = [t for t, y in zip(ids, lbl) if y == -100]
        dec_sup = tokenizer.decode(sup[:160], skip_special_tokens=False)
        assert "<tool_response>" not in dec_sup, "LEAK: tool_response found in supervised tokens!"
        assert "<|im_start|>user" not in dec_sup, "LEAK: user prompt found in supervised tokens!"
        print(
            f"  [OK] {ex['task_id']}: total={len(ids)} sup={len(sup)} masked={len(masked)} | sup_head={dec_sup[:120]!r}",
            flush=True,
        )


def compute_supervised_loss(model, inp, lbl, chunk_size: int = 512):
    """Compute exact shifted cross-entropy ONLY on supervised (lbl != -100) assistant tokens,
    chunked across lm_head in slices of `chunk_size` (~0.5 GB peak VRAM instead of ~5 GB).
    """
    import torch.nn.functional as F
    base = model.base_model.model if hasattr(model, "base_model") else model
    backbone = getattr(getattr(base, "model", None), "language_model", None) or getattr(base, "model", None)
    lm_head = getattr(base, "lm_head", None)
    if backbone is None or lm_head is None:
        return model(input_ids=inp, labels=lbl).loss

    shift_labels = lbl[:, 1:]  # [1, T-1]
    mask = shift_labels != -100
    hidden = backbone(input_ids=inp, use_cache=False).last_hidden_state  # [1, T, H]
    shift_hidden = hidden[:, :-1, :][mask]  # [N_sup, H]
    targets = shift_labels[mask]  # [N_sup]
    n_sup = targets.numel()
    loss_sum = torch.zeros((), dtype=torch.float32, device=inp.device)
    for s in range(0, n_sup, chunk_size):
        e = min(s + chunk_size, n_sup)
        chunk_logits = lm_head(shift_hidden[s:e])
        loss_sum = loss_sum + F.cross_entropy(chunk_logits.float(), targets[s:e], reduction="sum")
    return loss_sum / max(1, n_sup)


@torch.no_grad()
def eval_loss(model, val_examples, device):
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    for ex in val_examples:
        inp = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
        lbl = torch.tensor([ex["labels"]], dtype=torch.long, device=device)
        loss = compute_supervised_loss(model, inp, lbl)
        n_sup = ex["sup_tokens"]
        tot_loss += loss.item() * n_sup
        tot_tok += n_sup
    model.train()
    return tot_loss / max(1, tot_tok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="ornith-ai/Ornith-1.5-9B")
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--out-dir", default="ornith_pi_out")
    ap.add_argument("--max-seq-len", type=int, default=12288)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.10)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--qlora-4bit", action="store_true", help="Load frozen base in NF4 4-bit with BF16 compute (fits 24GB L4 with zero OOM)")
    ap.add_argument("--qsa-only", action="store_true", help="Target ONLY the 32 full-attention projections (freeze all 24 GDN layers)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer & model: {args.base_model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)

    raw_train = load_jsonl(Path(args.train_jsonl))
    raw_val = load_jsonl(Path(args.val_jsonl))

    train_ex, skipped_tr = [], 0
    for r in raw_train:
        ex, sl = build_supervised_example(tokenizer, r, args.max_seq_len)
        if ex is None:
            skipped_tr += 1
        else:
            train_ex.append(ex)

    val_ex, skipped_va = [], 0
    for r in raw_val:
        ex, sl = build_supervised_example(tokenizer, r, args.max_seq_len)
        if ex is None:
            skipped_va += 1
        else:
            val_ex.append(ex)

    print(
        f"Dataset ready: train={len(train_ex)} (skipped>{args.max_seq_len}: {skipped_tr}), "
        f"val={len(val_ex)} (skipped: {skipped_va}), "
        f"max_train_len={max(e['seq_len'] for e in train_ex)}",
        flush=True,
    )
    verify_masks(tokenizer, train_ex, n_check=3)

    # Load Qwen3_5ForConditionalGeneration explicitly when available
    try:
        from transformers import Qwen3_5ForConditionalGeneration
        model_cls = Qwen3_5ForConditionalGeneration
    except ImportError:
        model_cls = AutoModelForCausalLM

    load_kwargs = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
    if args.qlora_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        print("Using 4-bit NF4 QLoRA (BF16 compute) for 24GB VRAM headroom", flush=True)

    model = model_cls.from_pretrained(args.base_model, **load_kwargs)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    # Inspect exact text-only projection names and anchor regex strictly to language_model layers
    if args.qsa_only:
        pat = re.compile(r"(?:^|\.)(?:language_model\.)?layers\.\d+\.self_attn\.(?:q|k|v|o)_proj$")
        expected_count = 32
    else:
        pat = re.compile(
            r"(?:^|\.)(?:language_model\.)?layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|linear_attn\.(?:in_proj_qkv|out_proj))$"
        )
        expected_count = 80
    matched = [
        name for name, mod in model.named_modules()
        if pat.search(name) and "visual" not in name and hasattr(mod, "weight")
    ]
    print(f"Matched target projections: {len(matched)} (qsa_only={args.qsa_only}, sample: {matched[:4]} ... {matched[-2:]})", flush=True)
    assert len(matched) == expected_count, f"Expected exactly {expected_count} projections, got {len(matched)}: {matched[:10]}"

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=matched,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Verify vision tower has zero trainable params
    vis_trainable = [n for n, p in model.named_parameters() if p.requires_grad and "visual" in n]
    assert not vis_trainable, f"Vision params accidentally trainable: {vis_trainable[:5]}"

    device = next(model.parameters()).device
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = math.ceil(len(train_ex) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    init_val = eval_loss(model, val_ex, device) if val_ex else float("nan")
    print(f"Step 0 (base) val_loss={init_val:.4f} | total_updates={total_steps} warmup={warmup_steps}", flush=True)

    history = [{"epoch": 0, "step": 0, "val_loss": round(init_val, 5)}]
    best_val = init_val
    global_step = 0
    t_start = time.time()

    model.train()
    for ep in range(1, args.epochs + 1):
        order = list(range(len(train_ex)))
        random.shuffle(order)
        ep_loss_sum = 0.0
        ep_tok_sum = 0
        optimizer.zero_grad(set_to_none=True)

        for idx_i, ex_idx in enumerate(order, 1):
            ex = train_ex[ex_idx]
            inp = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
            lbl = torch.tensor([ex["labels"]], dtype=torch.long, device=device)
            raw_loss = compute_supervised_loss(model, inp, lbl)
            loss = raw_loss / args.grad_accum
            loss.backward()

            ep_loss_sum += raw_loss.item() * ex["sup_tokens"]
            ep_tok_sum += ex["sup_tokens"]

            if idx_i % args.grad_accum == 0 or idx_i == len(order):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 10 == 0 or global_step == total_steps:
                    print(
                        f"  ep={ep}/{args.epochs} step={global_step:3d}/{total_steps} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} running_loss={ep_loss_sum/max(1,ep_tok_sum):.4f} "
                        f"elapsed={time.time()-t_start:.0f}s",
                        flush=True,
                    )

        tr_loss = ep_loss_sum / max(1, ep_tok_sum)
        va_loss = eval_loss(model, val_ex, device) if val_ex else float("nan")
        print(f"=== EPOCH {ep} DONE: train_loss={tr_loss:.4f} val_loss={va_loss:.4f} ===", flush=True)
        history.append({"epoch": ep, "step": global_step, "train_loss": round(tr_loss, 5), "val_loss": round(va_loss, 5)})

        ep_dir = out_dir / f"epoch_{ep}"
        model.save_pretrained(ep_dir)
        tokenizer.save_pretrained(ep_dir)
        if not math.isnan(va_loss) and va_loss < best_val:
            best_val = va_loss
            best_dir = out_dir / "best_lora"
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

    final_dir = out_dir / "final_lora"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)

    metrics = {
        "base_model": args.base_model,
        "targeted_projections": len(matched),
        "rank": args.rank,
        "alpha": args.alpha,
        "lr": args.lr,
        "epochs": args.epochs,
        "train_examples": len(train_ex),
        "val_examples": len(val_ex),
        "total_updates": global_step,
        "elapsed_s": round(time.time() - t_start, 1),
        "history": history,
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("TRAINING COMPLETE:", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
