"""Stage 3: repair the quantized model with QAD (quantization-aware distillation), comparing data sources.

Teacher = the BF16 customer checkpoint (frozen). Student = the same model fake-quantized (PTQ init).
Loss = KL(teacher || student) over the vocabulary. No gold labels are used anywhere, calibration included (gold answers
of the calib / qad_pool splits are deleted when the splits are built). Test is never used for a choice. Sources:
  generic  - WikiText text
  domain   - unlabeled tool-calling prompts + the TEACHER's own completion
  mined    - the domain prompts where the PTQ student disagrees with the teacher (label-free failure mining)
  parasail - prompts generated with a Parasail serverless model (`quantguard parasail gen-prompts`)
Every source gets the same number of optimizer steps, batch size and maximum sequence length. Sequences differ in real
length, so the report also shows the number of tokens each source trained on.
"""
import math
import random
import time

import torch
import torch.nn.functional as F

from quantguard import data as D
from quantguard import quant
from quantguard.common import (calib_batches, evaluate_bundle, general_chunks, get_splits, prompts_for, run_key,
                               set_seed, source_ckpt, teacher_completions, test_set)
from quantguard.metrics import _pad_right
from quantguard.modeling import free_memory, generate, load_model, load_tokenizer, turn_end
from quantguard.scoring import same_calls


def _seqs(tok, prompts, completions, end, seq_len, info):
    """prompt + teacher answer. Over-long pairs are skipped: cutting them would remove the answer they should teach."""
    out = []
    for prompt, completion in zip(prompts, completions):
        p = tok(prompt, add_special_tokens=False).input_ids
        c = tok(completion + end, add_special_tokens=False).input_ids
        if len(p) + len(c) <= seq_len:
            out.append({"ids": p + c, "n_prompt": len(p)})
    info["skipped_too_long"] = len(prompts) - len(out)
    if not out:
        raise ValueError(f"every sequence is longer than repair.seq_len={seq_len}")
    return out


def build_source(cfg, name, tok, teacher, teacher_id, student_ptq, splits):
    r = cfg["repair"]
    end = turn_end(tok)
    info = {}
    if name == "generic":
        text = D.get_wikitext("train", cfg["data"]["source"])
        chunks = D.text_chunks(tok, text, r["seq_len"], r["steps"] * r["batch_size"], seed=1, shuffle=True)
        seqs = [{"ids": c, "n_prompt": 0} for c in chunks]
    elif name in ("domain", "mined"):
        pool = splits["qad_pool"]
        comps = teacher_completions(cfg, teacher, teacher_id, tok, pool, "qad_pool")
        prompts = prompts_for(tok, pool)
        if name == "domain":
            keep = list(range(len(pool)))
        else:
            e = cfg["eval"]
            s_out = generate(student_ptq, tok, prompts, e["max_new_tokens"], e["gen_batch"], desc="mine")
            keep = [i for i, (a, b) in enumerate(zip(comps, s_out)) if not same_calls(a, b)]
            info["disagreement_rate"] = len(keep) / max(1, len(pool))
            if not keep:
                keep = list(range(len(pool)))
                info["note"] = "student agreed with teacher everywhere; fell back to all domain prompts"
        seqs = _seqs(tok, [prompts[i] for i in keep], [comps[i] for i in keep], end, r["seq_len"], info)
    elif name == "parasail":
        path = cfg.path("data", "parasail_prompts.jsonl")
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run `python -m quantguard parasail gen-prompts` first")
        rows = D.load_jsonl(path)
        comps = teacher_completions(cfg, teacher, teacher_id, tok, rows, "parasail")
        prompts = prompts_for(tok, rows)
        seqs = _seqs(tok, prompts, comps, end, r["seq_len"], info)
    else:
        raise ValueError(f"unknown repair source {name}")
    info["unique_sequences"] = len(seqs)
    return seqs, info


def train_qad(cfg, student, teacher, tok, seqs, label):
    r = cfg["repair"]
    dev = next(student.parameters()).device
    student.train()
    student.config.use_cache = False
    try:
        student.gradient_checkpointing_enable()
    except Exception:   # noqa: BLE001
        pass
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=r["lr"], weight_decay=0.0)
    warm = max(1, r["warmup"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / r["steps"]))))
    rng = random.Random(0)
    order, k = [], 0
    log, tokens, t0 = [], 0, time.time()
    for step in range(1, r["steps"] + 1):
        batch = []
        for _ in range(r["batch_size"]):
            if k >= len(order):
                order, k = rng.sample(range(len(seqs)), len(seqs)), 0
            batch.append(seqs[order[k]])
            k += 1
        ids, mask = _pad_right([b["ids"] for b in batch], tok.pad_token_id)
        ids, mask = ids.to(dev), mask.to(dev)
        weight = mask[:, 1:].float()
        if r["loss_on"] == "completion":
            for i, b in enumerate(batch):
                weight[i, :max(0, b["n_prompt"] - 1)] = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            lt = teacher(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            ls = student(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        lpt, lps = F.log_softmax(lt, -1), F.log_softmax(ls, -1)
        kl_tok = (lpt.exp() * (lpt - lps)).sum(-1)
        loss = (kl_tok * weight).sum() / weight.sum().clamp(min=1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        tokens += int(weight.sum().item())
        if step % r["log_every"] == 0 or step == 1:
            log.append({"step": step, "kl": loss.item()})
            print(f"  [{label}] step {step}/{r['steps']} KL {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
        del lt, ls, lpt, lps
    student.eval()
    student.config.use_cache = True
    try:
        student.gradient_checkpointing_disable()
    except Exception:   # noqa: BLE001
        pass
    return {"log": log, "train_tokens": tokens, "train_seconds": time.time() - t0}


def run(cfg, sources=None):
    r = cfg["repair"]
    fmt = r["format"]
    set_seed(cfg["data"]["seed"])
    splits = get_splits(cfg)
    src = source_ckpt(cfg)
    key = run_key(cfg, src)
    tok = load_tokenizer(src)
    test, dev, chunks = test_set(cfg, splits), splits["dev"], general_chunks(cfg, tok)
    teacher = load_model(src, cfg["model"]["dtype"])
    calib_out = teacher_completions(cfg, teacher, key["source_id"], tok, splits["calib"], "calib")
    calib = calib_batches(tok, splits["calib"], calib_out, cfg["quantize"]["calib_batch"])

    for name in sources or r["sources"]:
        set_seed(cfg["data"]["seed"])
        print(f"\n=== QAD {fmt} | source = {name} ===", flush=True)
        # FP32 master weights: QAD updates are ~1e-5 relative and would vanish in BF16
        student = load_model(src, "float32", train=True)
        student = quant.quantize(student, fmt, calib)
        try:
            seqs, info = build_source(cfg, name, tok, teacher, key["source_id"], student, splits)
        except Exception as e:   # noqa: BLE001
            print(f"[repair] source {name} skipped: {type(e).__name__}: {e}")
            cfg.save_result(f"qad_{fmt}_{name}_error", {"source": name, "error": f"{type(e).__name__}: {e}", "key": key})
            del student
            free_memory()
            continue
        print(f"  source {name}: {info}")
        train = train_qad(cfg, student, teacher, tok, seqs, f"qad-{name}")
        student.requires_grad_(False)
        res = evaluate_bundle(student, teacher, tok, cfg, test, chunks, f"{fmt}+qad[{name}]", dev=dev)
        res.update({"source": name, "format": fmt, "source_info": info, "train": train, "key": key})
        if r["export"]:
            try:
                res["export_dir"] = str(quant.export(student, tok, cfg.ckpt(f"{fmt}_qad_{name}"), key["source_id"],
                                                       f"{fmt}_qad_{name}"))
            except Exception as e:   # noqa: BLE001
                res["export_error"] = f"{type(e).__name__}: {e}"
                print(f"[export] failed: {res['export_error']}")
        cfg.save_result(f"qad_{fmt}_{name}", res)
        del student
        free_memory()
