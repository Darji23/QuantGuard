"""Minimal stand-in for vLLM so the worker plumbing can be smoke-tested on CPU. Not used on Colab."""
import json
import sys
from types import SimpleNamespace


class SamplingParams:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class LLM:
    def __init__(self, model, kv_cache_dtype="auto", **kw):
        print(f"INFO [stub] Using FakeKernel for {model} with kv_cache_dtype={kv_cache_dtype}", flush=True)
        if kv_cache_dtype == "nvfp4":
            print("ERROR [stub] nvfp4 KV cache not supported on this GPU", file=sys.stderr)
            raise ValueError("unsupported kv cache dtype")
        self.model = model
        cc = SimpleNamespace(num_gpu_blocks=100, block_size=16 * (2 if kv_cache_dtype == "fp8" else 1))
        self.llm_engine = SimpleNamespace(vllm_config=SimpleNamespace(cache_config=cc))

    def generate(self, prompts, sp, use_tqdm=False):
        outs, top1 = [], None
        if getattr(sp, "prompt_logprobs", None):          # a faithful engine: the real model's own predictions
            import torch
            from transformers import AutoModelForCausalLM
            m = AutoModelForCausalLM.from_pretrained(self.model, dtype=torch.float32).eval()
            with torch.no_grad():
                top1 = [m(torch.tensor([p["prompt_token_ids"]])).logits[0].log_softmax(-1) for p in prompts]
        for k, p in enumerate(prompts):
            ids = p["prompt_token_ids"]
            if getattr(sp, "prompt_logprobs", None):
                pl = [None]
                for pos, t in enumerate(ids[1:]):
                    lp, best = top1[k][pos], int(top1[k][pos].argmax())
                    pl.append({t: SimpleNamespace(logprob=float(lp[t]), rank=2),
                               best: SimpleNamespace(logprob=float(lp[best]), rank=1)})
                outs.append(SimpleNamespace(prompt_logprobs=pl, outputs=[SimpleNamespace(text="", token_ids=[0])]))
            else:
                text = json.dumps([{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}])
                outs.append(SimpleNamespace(prompt_logprobs=None, outputs=[SimpleNamespace(text=text, token_ids=[1] * 9)]))
        return outs
