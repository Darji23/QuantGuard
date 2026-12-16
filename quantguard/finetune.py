"""Stage 1: make the 'customer checkpoint' - a LoRA fine-tune for tool calling, merged into BF16 weights."""
import math
import random
import time

import torch

from quantguard.common import evaluate_bundle, get_splits, run_key, set_seed, splits_meta, test_set
from quantguard.metrics import _pad_right, labelled_sequence
from quantguard.modeling import free_memory, load_model, load_tokenizer
from quantguard.provenance import write_meta


def _sequences(tok, examples, max_len):
    """(ids, labels) per example. Over-long examples are skipped, never cut in the middle of an answer."""
    seqs = []
    for ex in examples:
        p, a, _ = labelled_sequence(tok, ex)
        if len(p) + len(a) <= max_len:
            seqs.append((p + a, [-100] * len(p) + a))
    if not seqs:
        raise SystemExit("finetune.max_len is shorter than every training example")
    if len(seqs) < len(examples):
        print(f"[finetune] skipped {len(examples) - len(seqs)} examples longer than {max_len} tokens")
    return seqs


def _batches(tok, seqs, bs, seed):
    seqs = list(seqs)
    random.Random(seed).shuffle(seqs)
    for b in range(0, len(seqs), bs):
        chunk = seqs[b:b + bs]
        ids, mask = _pad_right([s for s, _ in chunk], tok.pad_token_id)
        lab, _ = _pad_right([l for _, l in chunk], -100)
        yield ids, mask, lab


def run(cfg):
    from peft import LoraConfig, get_peft_model
    f = cfg["finetune"]
    set_seed(cfg["data"]["seed"])
    base = cfg["model"]["base_id"]
    tok = load_tokenizer(base)
    splits = get_splits(cfg, tok)
    test = test_set(cfg, splits)
    results = {"base_model": base}

    model = load_model(base, cfg["model"]["dtype"], train=True)
    if f["eval_base"]:
        results["base"] = evaluate_bundle(model, None, tok, cfg, test, None, "base", with_kl=False)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.enable_input_require_grads()
    lora = LoraConfig(r=f["lora_r"], lora_alpha=f["lora_alpha"], lora_dropout=f["lora_dropout"], task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    for p in model.parameters():          # LoRA weights in FP32 so small updates are not lost in BF16
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=f["lr"], weight_decay=0.0)
    seqs = _sequences(tok, splits["train"], f["max_len"])
    n_batches = math.ceil(len(seqs) / f["batch_size"])
    total = max(1, f["epochs"] * n_batches // f["grad_accum"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=f["lr"], total_steps=total, pct_start=0.05)
    dev = next(model.parameters()).device
    log, step, t0 = [], 0, time.time()
    model.train()
    for ep in range(f["epochs"]):
        for k, (ids, mask, lab) in enumerate(_batches(tok, seqs, f["batch_size"], ep)):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), labels=lab.to(dev)).loss
            (loss / f["grad_accum"]).backward()
            if (k + 1) % f["grad_accum"] == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if step < total:
                    sched.step()
                step += 1
                if step % f["log_every"] == 0 or step == 1:
                    log.append({"step": step, "loss": loss.item()})
                    print(f"  step {step}/{total} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    results["train_log"] = log
    results["train_seconds"] = time.time() - t0

    model = model.merge_and_unload()
    model = model.to(torch.bfloat16)
    model.config.use_cache = True
    out = cfg.ckpt("ft_bf16")
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    model.generation_config.save_pretrained(out)
    write_meta(out, kind="finetune", base_model=base, splits_id=splits_meta(cfg)["id"], finetune=dict(f))
    results["key"] = run_key(cfg, out)
    print(f"[finetune] merged checkpoint -> {out}")

    model.eval()
    model.requires_grad_(False)
    if dev.type == "cpu":
        model = model.float()
    results["ft"] = evaluate_bundle(model, None, tok, cfg, test, None, "fine-tuned", with_kl=False)
    cfg.save_result("finetune", results)
    del model
    free_memory()
    return results
