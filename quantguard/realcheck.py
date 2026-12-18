"""Stage 4: real kernels. Load every exported checkpoint in vLLM and compare with the simulated results.

Also the bring-up check: does the BF16 checkpoint behave the same in vLLM as in Hugging Face?
(top-1 agreement on WikiText and the same tool-call accuracy). A model that loads can still give wrong answers.

Every checkpoint answers test, dev and BFCL. `--checkpoints base` scores the model before fine-tuning in the same way.
"""
import json
import math

from pathlib import Path

from quantguard.common import (bfcl_set, check_derived, general_chunks, get_splits, gpu_name, prompts_for, run_key,
                               source_ckpt, test_set, versions)
from quantguard.metrics import top1_lists
from quantguard.modeling import free_memory, load_model, load_tokenizer, turn_end
from quantguard.provenance import ckpt_id, digest
from quantguard.scoring import agreement, score_toolcalls
from quantguard.vllm_run import kernel_flags, run_worker


def _checkpoints(cfg):
    want = cfg["real"]["checkpoints"]
    root = cfg.root / "ckpt"
    found = sorted(p.name for p in root.iterdir() if (p / "config.json").exists()) if root.exists() else []
    if want != "auto":
        found = [c for c in want if c in found]
    return sorted(found, key=lambda n: (n != "ft_bf16", n))


def _hf_reference(cfg, src, source_id, chunks):
    """Top-1 token at every position from Hugging Face, one row per chunk. Cached per weights + text."""
    path = cfg.path("data", f"hf_ref_top1_{digest([source_id, chunks])}.json")
    if path.exists():
        return json.loads(path.read_text())
    m = load_model(src, cfg["model"]["dtype"])
    rows, ppl = top1_lists(m, chunks)
    del m
    free_memory()                       # vLLM needs the GPU next
    ref = {"top1": rows, "ppl": ppl}
    path.write_text(json.dumps(ref))
    return ref


def run(cfg, checkpoints=None):
    splits = get_splits(cfg)
    src = source_ckpt(cfg)
    key = run_key(cfg, src)
    tok = load_tokenizer(src)
    test, chunks = test_set(cfg, splits), general_chunks(cfg, tok)
    sets = {"toolcall": test, "dev_toolcall": splits["dev"], "bfcl": bfcl_set(cfg, splits)}
    room = cfg["real"]["max_model_len"] - cfg["eval"]["max_new_tokens"]
    prompts = {k: [tok(p, add_special_tokens=False).input_ids for p in prompts_for(tok, v)] for k, v in sets.items()}
    long = [len(p) for v in prompts.values() for p in v if len(p) > room]
    if long:
        raise SystemExit(f"{len(long)} prompts don't fit (longest {max(long)} tokens): raise real.max_model_len")
    ref = _hf_reference(cfg, src, key["source_id"], chunks)

    for name in checkpoints or _checkpoints(cfg):
        print(f"\n=== real kernels: {name} ===", flush=True)
        is_base = name == "base"
        problem = None if is_base else check_derived(cfg, name, src)
        if problem:
            print(f"  SKIPPED: {name} {problem}")
            continue
        path = cfg["model"]["base_id"] if is_base else str(cfg.ckpt(name))
        spec = {"model": path, "max_model_len": cfg["real"]["max_model_len"],
                "gpu_mem": cfg["real"]["gpu_mem"],
                "tasks": [{"name": k, "type": "generate", "prompts": v,
                           "max_tokens": cfg["eval"]["max_new_tokens"], "stop": [turn_end(tok)]}
                          for k, v in prompts.items() if v] +
                         [{"name": "general", "type": "logprobs", "prompts": chunks}]}
        out = run_worker(spec, name)
        res = {"checkpoint": name, "key": key, "ckpt_id": ckpt_id(path), "gpu": gpu_name(), "versions": versions()}
        files = [] if is_base else list(Path(path).glob("*.safetensors"))
        if files:
            res["weights_gb"] = sum(f.stat().st_size for f in files) / 1e9
        if "error" in out:
            res.update(out)
            print(f"  FAILED: {out['error']}\n{out['log_tail']}")
        else:
            for k, v in sets.items():
                if v:
                    res[k] = score_toolcalls(out["tasks"][k]["texts"], v)
            tc = res["toolcall"]
            g = out["tasks"]["general"]
            res.update({"samples": out["tasks"]["toolcall"]["texts"][:5],
                        "general": {"ppl": math.exp(g["nll"] / max(1, g["n_tokens"])),
                                    "top1_agree_vs_hf_bf16": agreement(g["top1"], ref["top1"]),
                                    "ppl_hf_bf16": ref["ppl"]},
                        "kv_cache_tokens": out.get("kv_cache_tokens"), "load_seconds": out.get("load_seconds"),
                        "kernels": kernel_flags(out["log"]), "log": out["log"][:60]})
            sim = cfg.load_result("ptq_bf16" if name == "ft_bf16" else
                                  (f"ptq_{name}" if "_qad_" not in name else f"qad_{name.replace('_qad_', '_')}"))
            if sim and sim.get("key") == key and not is_base:
                res["simulated_toolcall"] = sim["toolcall"]
            print(f"  [{name}] valid={tc['valid_json']:.3f} exact={tc['exact_acc']:.3f} | dev="
                  f"{res['dev_toolcall']['exact_acc']:.3f} | BFCL="
                  f"{res['bfcl']['exact_acc'] if 'bfcl' in res else float('nan'):.3f} | top-1 vs HF BF16="
                  f"{res['general']['top1_agree_vs_hf_bf16']:.4f} | kernels={res['kernels']}")
            if name == "ft_bf16" and res["general"]["top1_agree_vs_hf_bf16"] < 0.98:
                print("  WARNING: BF16 in vLLM does not match Hugging Face. Fix this before trusting other results.")
        cfg.save_result(f"real_{name}", res)
