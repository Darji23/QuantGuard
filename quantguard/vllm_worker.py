"""Runs one vLLM engine in its own process (so GPU memory is fully released afterwards).

python -m quantguard.vllm_worker --spec spec.json --out out.json

spec = {"model": path, "kv_cache_dtype": "auto"|"fp8"|"nvfp4", "max_model_len": int, "gpu_mem": float,
        "tasks": [{"name": str, "type": "generate", "prompts": [[ids...]], "max_tokens": int},
                  {"name": str, "type": "logprobs", "prompts": [[ids...]]}]}
"""
import argparse
import json
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = json.load(open(a.spec))

    from vllm import LLM, SamplingParams

    t0 = time.time()
    kwargs = dict(model=spec["model"], kv_cache_dtype=spec.get("kv_cache_dtype", "auto"),
                  max_model_len=spec.get("max_model_len", 4096), gpu_memory_utilization=spec.get("gpu_mem", 0.8),
                  seed=0)
    if spec.get("enforce_eager"):
        kwargs["enforce_eager"] = True
    llm = LLM(**kwargs)
    res = {"load_seconds": time.time() - t0, "tasks": {}}
    try:
        cc = llm.llm_engine.vllm_config.cache_config
        res["kv_cache_tokens"] = int(cc.num_gpu_blocks * cc.block_size)
    except Exception as e:   # noqa: BLE001
        res["kv_cache_tokens_error"] = repr(e)

    for task in spec.get("tasks", []):
        t1 = time.time()
        prompts = [{"prompt_token_ids": ids} for ids in task["prompts"]]
        if task["type"] == "generate":
            sp = SamplingParams(temperature=0.0, max_tokens=task.get("max_tokens", 160),
                                stop=task.get("stop") or None, skip_special_tokens=True)
            outs = llm.generate(prompts, sp, use_tqdm=False)
            out = {"texts": [o.outputs[0].text for o in outs],
                   "output_tokens": sum(len(o.outputs[0].token_ids) for o in outs)}
        elif task["type"] == "logprobs":
            sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
            outs = llm.generate(prompts, sp, use_tqdm=False)
            nll, n, top1 = 0.0, 0, []
            for ids, o in zip(task["prompts"], outs):
                row = []
                for pos, lp in enumerate(o.prompt_logprobs or []):
                    if pos == 0 or lp is None:
                        continue
                    nll -= lp[ids[pos]].logprob
                    n += 1
                    row.append(next(t for t, l in lp.items() if l.rank == 1))
                top1.append(row)
            out = {"nll": nll, "n_tokens": n, "top1": top1}
        else:
            raise ValueError(task["type"])
        out["seconds"] = time.time() - t1
        res["tasks"][task["name"]] = out
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
