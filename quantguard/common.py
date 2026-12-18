"""Helpers shared by the stages: splits, provenance, teacher outputs, calibration, and the evaluation bundle."""
import importlib.metadata
import json
import time

import torch

from quantguard import data as D
from quantguard.metrics import general_kl, token_role_kl
from quantguard.modeling import generate, load_tokenizer, render, turn_end
from quantguard.provenance import ckpt_id, digest, read_meta
from quantguard.scoring import score_toolcalls

_SPLIT_KEYS = ("source", "xlam_id", "xlam_revision", "max_prompt_tokens", "max_answer_tokens", "n_train", "n_calib",
               "n_qad_pool", "n_dev", "n_test", "seed", "holdout_tool_frac", "near_dup_jaccard", "bfcl", "bfcl_id",
               "bfcl_revision")


# ---------------------------------------------------------------------------
# Splits and provenance
# ---------------------------------------------------------------------------
def get_splits(cfg, tok=None):
    """Load the splits, building them on first use. They are frozen for the life of a run directory.

    Rebuilding them with other settings could move training examples into the test set of a model that already exists,
    so a changed data config is an error: use a new run_dir instead.
    """
    paths = {k: cfg.path("data", f"{k}.jsonl") for k in D.FILES}
    meta_p = cfg.path("data", "splits_meta.json")
    want = {**{k: cfg["data"].get(k) for k in _SPLIT_KEYS}, "tokenizer": cfg["model"]["base_id"]}
    if meta_p.exists() and all(p.exists() for p in paths.values()):
        meta = json.loads(meta_p.read_text())
        changed = {k: (meta["config"].get(k), v) for k, v in want.items() if meta["config"].get(k) != v}
        if changed:
            raise SystemExit(f"[data] {cfg.root} was built with a different data config (old, new): {changed}.\n"
                             "Use a new run_dir (or --set eval.limit=N for a quick look at fewer test examples).")
        splits = {k: D.load_jsonl(p) for k, p in paths.items()}
        if digest(splits) != meta["id"]:
            raise SystemExit("[data] the split files were edited after they were built; use a new run_dir")
        return splits
    if any(p.exists() for p in paths.values()):
        raise SystemExit(f"[data] {cfg.root}/data holds splits from an older version or an unfinished build; "
                         "use a new run_dir")
    tok = tok or load_tokenizer(cfg["model"]["base_id"])
    t0 = time.time()
    splits, info = D.build_splits(cfg, tok, lambda m: render(tok, m))
    for k, rows in splits.items():
        D.save_jsonl(paths[k], rows)
    splits = {k: D.load_jsonl(p) for k, p in paths.items()}
    meta_p.write_text(json.dumps({"id": digest(splits), "config": want, "info": info}, indent=2))
    print(f"[data] built leak-checked splits in {time.time() - t0:.0f}s: {info}")
    return splits


def splits_meta(cfg):
    p = cfg.path("data", "splits_meta.json")
    return json.loads(p.read_text()) if p.exists() else {}


def test_set(cfg, splits):
    return splits["test"][: cfg["eval"]["limit"] or None]


def bfcl_set(cfg, splits):
    return splits["bfcl"][: cfg["eval"]["limit"] or None]


def gpu_name():
    """Asks nvidia-smi, so that this process does not take GPU memory itself."""
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=20)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def source_ckpt(cfg):
    """The BF16 customer checkpoint that everything is derived from and compared with."""
    ft = cfg.ckpt("ft_bf16")
    if not (ft / "config.json").exists():
        raise SystemExit(f"{ft} not found. Run `finetune` first, or copy the customer's checkpoint there.")
    trained_on = read_meta(ft).get("splits_id")
    if trained_on and trained_on != splits_meta(cfg).get("id"):
        raise SystemExit(f"{ft} was trained on different splits, so this test set may leak. Use a new run_dir.")
    return str(ft)


def run_key(cfg, src):
    """Stored in every result. The report ignores results whose key differs from the current one."""
    return {"source_id": ckpt_id(src), "splits_id": splits_meta(cfg).get("id"), "limit": cfg["eval"]["limit"],
            "max_new_tokens": cfg["eval"]["max_new_tokens"]}


def check_derived(cfg, name, src):
    """Error text if checkpoint `name` was not made from the current BF16 checkpoint, else None."""
    if name == "ft_bf16":
        return None
    made_from = read_meta(cfg.ckpt(name)).get("source_id")
    return None if made_from == ckpt_id(src) else f"was made from another BF16 checkpoint ({made_from}); rebuild it"


def versions():
    out = {}
    for p in ("torch", "transformers", "peft", "nvidia-modelopt", "vllm", "datasets"):
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


# ---------------------------------------------------------------------------
# Prompts, teacher outputs, calibration
# ---------------------------------------------------------------------------
def prompts_for(tok, examples):
    return [render(tok, D.messages_for(ex)) for ex in examples]


def teacher_completions(cfg, teacher, teacher_id, tok, examples, name):
    """Greedy outputs of the BF16 model. The cache key covers the weights and the prompts, so it cannot go stale."""
    e = cfg["eval"]
    prompts = prompts_for(tok, examples)
    key = digest([teacher_id, prompts, e["max_new_tokens"]])
    path = cfg.path("data", f"teacher_{name}_{key}.json")
    if path.exists():
        return json.loads(path.read_text())
    outs = generate(teacher, tok, prompts, e["max_new_tokens"], e["gen_batch"], desc=f"teacher-{name}")
    path.write_text(json.dumps(outs, ensure_ascii=False))
    return outs


def calib_batches(tok, examples, completions, batch_size=1):
    """Calibration sequences: unlabeled prompts + the BF16 model's OWN answers (no gold labels).
    Batch size 1 means no padding tokens reach the calibrator."""
    from quantguard.metrics import _pad_right
    end = turn_end(tok)
    seqs = [tok(p, add_special_tokens=False).input_ids + tok(c + end, add_special_tokens=False).input_ids
            for p, c in zip(prompts_for(tok, examples), completions)]
    return [_pad_right(seqs[b:b + batch_size], tok.pad_token_id) for b in range(0, len(seqs), batch_size)]


def export_calibration(cfg):
    """data/calib_tokens.json: the same calibration sequences `ptq` uses, for scripts/quantize_llmcompressor.py."""
    from quantguard.modeling import load_model
    splits = get_splits(cfg)
    src = source_ckpt(cfg)
    sid = ckpt_id(src)
    tok = load_tokenizer(src)
    teacher = load_model(src, cfg["model"]["dtype"])
    outs = teacher_completions(cfg, teacher, sid, tok, splits["calib"], "calib")
    seqs = [ids[0].tolist() for ids, _ in calib_batches(tok, splits["calib"], outs, 1)]
    path = cfg.path("data", "calib_tokens.json")
    path.write_text(json.dumps({"source_id": sid, "sequences": seqs}))
    print(f"[calib] {len(seqs)} unlabeled sequences -> {path}")


def general_chunks(cfg, tok):
    d = cfg["data"]
    text = D.get_wikitext("test", d["source"])
    return D.text_chunks(tok, text, d["wikitext_len"], d["wikitext_seqs"])


def evaluate_bundle(model, ref, tok, cfg, test, chunks, label, with_kl=True, dev=None):
    """Tool-call skill (generation) + token-role KL + general KL. `dev` is scored too when given: choices between
    configs are made on dev, and test is only reported."""
    e = cfg["eval"]
    t0 = time.time()
    preds = generate(model, tok, prompts_for(tok, test), e["max_new_tokens"], e["gen_batch"], desc=label)
    res = {"label": label, "toolcall": score_toolcalls(preds, test), "samples": preds[:5], "versions": versions()}
    if dev:
        dp = generate(model, tok, prompts_for(tok, dev), e["max_new_tokens"], e["gen_batch"], desc=f"{label}-dev")
        res["dev_toolcall"] = score_toolcalls(dp, dev)
    if with_kl and ref is not None:
        res["token_roles"] = token_role_kl(model, ref, tok, test, e["kl_batch"])
        res["general"] = general_kl(model, ref, chunks)
    res["eval_seconds"] = time.time() - t0
    tc = res["toolcall"]
    msg = f"[{label}] valid={tc['valid_json']:.3f} names={tc['name_acc']:.3f} exact={tc['exact_acc']:.3f}"
    if "general" in res:
        msg += f" | answer KL={res['token_roles']['all']['kl']:.4f} general KL={res['general']['kl']:.4f}"
    print(msg, flush=True)
    return res


def set_seed(seed):
    import random
    random.seed(seed)
    torch.manual_seed(seed)
