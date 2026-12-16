"""Stage 5: KV-cache quantization on long agent traces (real vLLM kernels).

Each trace is a long multi-turn session of order lookups. The final request needs the tracking number
returned many turns earlier, among dozens of similar distractor tracking numbers. We check whether the model
still emits cancel_shipment(tracking_number=<the right one>) when the KV cache is stored in FP8 or NVFP4.
"""
from collections import defaultdict

from quantguard import data as D
from quantguard.common import check_derived, get_splits, run_key, source_ckpt
from quantguard.modeling import load_tokenizer, render, turn_end
from quantguard.scoring import parse_calls
from quantguard.vllm_run import kernel_flags, run_worker


def score_trace(text, trace):
    calls = parse_calls(text) or []
    got = [str(c.get("arguments", {}).get("tracking_number", "")) for c in calls if isinstance(c.get("arguments"), dict)]
    if trace["needle"] in got:
        return "correct"
    if any(g in trace["distractors"] for g in got):
        return "distractor"
    return "wrong" if calls else "invalid"


def run(cfg, dtypes=None):
    k = cfg["kvcache"]
    get_splits(cfg)
    src = source_ckpt(cfg)
    ckpt = cfg.ckpt(k["checkpoint"])
    problem = None if (ckpt / "config.json").exists() else "does not exist"
    problem = problem or check_derived(cfg, k["checkpoint"], src)
    if problem:
        raise SystemExit(f"[kv] checkpoint {k['checkpoint']} {problem}")
    tok = load_tokenizer(str(ckpt))
    traces = D.build_traces(tok, lambda m: render(tok, m), k["lengths"], k["traces_per_length"],
                            seed=cfg["data"]["seed"])
    ids = [tok(render(tok, t["messages"]), add_special_tokens=False).input_ids for t in traces]
    limit = k["max_model_len"] - 64
    keep = [i for i, x in enumerate(ids) if len(x) <= limit]
    if not keep:
        raise SystemExit("[kv] every trace is longer than kvcache.max_model_len")
    if len(keep) < len(ids):
        print(f"[kv] dropping {len(ids) - len(keep)} traces longer than max_model_len")
    traces, ids = [traces[i] for i in keep], [ids[i] for i in keep]
    print(f"[kv] {len(traces)} traces, lengths {min(map(len, ids))}-{max(map(len, ids))} tokens")

    results = {"checkpoint": str(ckpt), "key": run_key(cfg, src), "dtypes": {}}
    for dt in dtypes or k["dtypes"]:
        spec = {"model": str(ckpt), "kv_cache_dtype": dt, "max_model_len": k["max_model_len"], "gpu_mem": k["gpu_mem"],
                "tasks": [{"name": "traces", "type": "generate", "prompts": ids, "max_tokens": 64,
                           "stop": [turn_end(tok)]}]}
        out = run_worker(spec, f"kv={dt}")
        if "error" in out:
            results["dtypes"][dt] = {"error": out["error"], "log_tail": out["log_tail"]}
            print(f"  kv={dt} FAILED (often: this KV dtype is not supported on this GPU / vLLM version)")
            continue
        texts = out["tasks"]["traces"]["texts"]
        by_len = defaultdict(lambda: defaultdict(int))
        by_depth = defaultdict(lambda: defaultdict(int))
        for t, txt in zip(traces, texts):
            s = score_trace(txt, t)
            by_len[t["target_len"]][s] += 1
            by_depth[t["depth"]][s] += 1

        def acc(d):
            return {str(key): {"accuracy": v["correct"] / max(1, sum(v.values())), **dict(v)} for key, v in d.items()}

        results["dtypes"][dt] = {"by_length": acc(by_len), "by_depth": acc(by_depth),
                                 "accuracy": sum(score_trace(x, t) == "correct" for x, t in zip(texts, traces)) / len(texts),
                                 "correct_vec": [int(score_trace(x, t) == "correct") for x, t in zip(texts, traces)],
                                 "kv_cache_tokens": out.get("kv_cache_tokens"), "kernels": kernel_flags(out["log"]),
                                 "samples": texts[:3], "log": out["log"][:40]}
        r = results["dtypes"][dt]
        print(f"  kv={dt}: recall={r['accuracy']:.3f} | KV capacity={r['kv_cache_tokens']} tokens")
    cfg.save_result("kvcache", results)
    return results
