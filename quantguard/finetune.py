"""Stage 1: make the 'customer checkpoint' - a LoRA fine-tune for tool calling, merged into BF16 weights."""
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from quantguard.common import evaluate_bundle, get_splits, run_key, set_seed, splits_meta, test_set
from quantguard.metrics import _pad_right, labelled_sequence
from quantguard.modeling import free_memory, load_model, load_tokenizer
from quantguard.provenance import digest, read_meta, write_meta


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
    """Shuffled batches of similar length: sorted only inside windows of 64 batches, which saves padding (time, memory).
    The order depends on nothing but the seed, so an interrupted run can continue at the same batch."""
    rng = random.Random(seed)
    seqs = list(seqs)
    rng.shuffle(seqs)
    chunks = []
    for w in range(0, len(seqs), 64 * bs):
        window = sorted(seqs[w:w + 64 * bs], key=lambda s: len(s[0]))
        chunks += [window[b:b + bs] for b in range(0, len(window), bs)]
    rng.shuffle(chunks)
    for chunk in chunks:
        ids, mask = _pad_right([s for s, _ in chunk], tok.pad_token_id)
        lab, _ = _pad_right([l for _, l in chunk], -100)
        yield ids, mask, lab


def _save_state(path, key, params, opt, sched, **progress):
    """Everything needed to continue, written to a temporary file first so a disconnect can't leave a broken one."""
    tmp = path.with_suffix(".tmp")
    torch.save({"key": key, "params": [p.detach().cpu() for p in params], "opt": opt.state_dict(),
                "sched": sched.state_dict(), "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [], **progress}, tmp)
    os.replace(tmp, path)


def _load_state(path, key, params, opt, sched):
    if not path.exists():
        return None
    st = torch.load(path, map_location="cpu", weights_only=True)
    if st["key"] != key:
        print("[finetune] found training state from other settings or data: starting from the beginning")
        return None
    with torch.no_grad():
        for p, saved in zip(params, st["params"]):
            p.copy_(saved)
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    torch.set_rng_state(st["rng"])
    if st["cuda_rng"] and len(st["cuda_rng"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(st["cuda_rng"])
    return st


def _answer_loss(model, ids, mask, labels):
    """Mean cross-entropy over the answer tokens: the same value as the model's own `labels=` loss. Logits are computed
    only where some row has an answer token, which saves gigabytes with a 151k-word vocabulary."""
    keep = (labels[:, 1:] != -100).any(0).nonzero().squeeze(-1)          # positions that predict an answer token
    logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=keep).logits.float()
    return F.cross_entropy(logits.flatten(0, 1), labels[:, keep + 1].flatten(), ignore_index=-100)


def run(cfg):
    from peft import LoraConfig, get_peft_model
    f = cfg["finetune"]
    set_seed(cfg["data"]["seed"])
    base = cfg["model"]["base_id"]
    tok = load_tokenizer(base)
    splits = get_splits(cfg, tok)
    test = test_set(cfg, splits)
    results = {"base_model": base}
    state_path = cfg.path("ckpt_train", "state.pt")
    state_key = digest([base, splits_meta(cfg)["id"], cfg["data"]["seed"],
                        {k: v for k, v in f.items() if k not in ("log_every", "save_every", "eval_base", "eval_after")}])
    out = cfg.ckpt("ft_bf16")
    if read_meta(out).get("train_key") == state_key:
        print(f"[finetune] {out} was already trained with exactly these settings: nothing to do")
        return None

    model = load_model(base, cfg["model"]["dtype"], train=True)
    if f["eval_base"]:
        results["base"] = evaluate_bundle(model, None, tok, cfg, test, None, "base", with_kl=False)
        free_memory()                     # give the evaluation's cached memory back before training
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
    st = _load_state(state_path, state_key, params, opt, sched) or {"ep": 0, "k": 0, "step": 0, "log": [], "seconds": 0.0}
    log, step, t0 = st["log"], st["step"], time.time() - st["seconds"]
    print(f"[finetune] {len(seqs)} examples, {total} steps" + (f", continuing after step {step}" if step else ""), flush=True)
    model.train()
    recent = []                              # losses since the last progress line
    for ep in range(st["ep"], f["epochs"]):
        for k, (ids, mask, lab) in enumerate(_batches(tok, seqs, f["batch_size"], ep)):
            if ep == st["ep"] and k < st["k"]:
                continue                     # done before the interruption
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = _answer_loss(model, ids.to(dev), mask.to(dev), lab.to(dev))
            (loss / f["grad_accum"]).backward()
            recent.append(loss.item())
            if (k + 1) % f["grad_accum"] == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if step < total:
                    sched.step()
                step += 1
                if step % f["log_every"] == 0 or step == 1:
                    log.append({"step": step, "loss": sum(recent) / len(recent)})
                    el = time.time() - t0
                    print(f"  step {step}/{total} mean loss {log[-1]['loss']:.4f} ({el:.0f}s, about "
                          f"{el / step * (total - step) / 60:.0f} min left)", flush=True)
                    recent = []
                if step % f["save_every"] == 0 and step < total:
                    _save_state(state_path, state_key, params, opt, sched, ep=ep, k=k + 1, step=step, log=log,
                                seconds=time.time() - t0)
    results["train_log"] = log
    results["train_seconds"] = time.time() - t0

    model = model.merge_and_unload()
    model = model.to(torch.bfloat16)
    model.config.use_cache = True
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    model.generation_config.save_pretrained(out)
    write_meta(out, kind="finetune", base_model=base, splits_id=splits_meta(cfg)["id"], train_key=state_key,
               finetune=dict(f))
    results["key"] = run_key(cfg, out)
    cfg.save_result("finetune", results)
    state_path.unlink(missing_ok=True)
    print(f"[finetune] merged checkpoint -> {out}")

    if f["eval_after"]:
        model.eval()
        model.requires_grad_(False)
        if dev.type == "cpu":
            model = model.float()
        results["ft"] = evaluate_bundle(model, None, tok, cfg, test, None, "fine-tuned", with_kl=False)
        cfg.save_result("finetune", results)
    else:
        print("[finetune] next: python -m quantguard realcheck --checkpoints base ft_bf16")
    del model
    free_memory()
    return results
