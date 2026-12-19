"""Config loading. One YAML file drives every stage; values missing from it fall back to DEFAULTS."""
import copy
import json
import os
from pathlib import Path

import yaml

DEFAULTS = {
    "run_dir": "runs/qg",
    "model": {"base_id": "Qwen/Qwen3-1.7B", "dtype": "bfloat16"},
    "data": {
        "source": "xlam",                       # xlam | synthetic
        "xlam_id": "Salesforce/xlam-function-calling-60k",
        "xlam_revision": None,                  # pin a dataset commit for exact reproducibility
        "max_prompt_tokens": 896, "max_answer_tokens": 240,
        "n_train": "all",                       # every example left after the leakage rules; or a number
        "n_calib": 256, "n_qad_pool": 1200, "n_dev": 500, "n_test": 2000,
        "holdout_tool_frac": 0.10,              # functions that appear only in the "unseen" half of test
        "near_dup_jaccard": 0.8,                # drop training queries this similar to a dev / test query
        "seed": 0,
        "bfcl": True,                           # second test: BFCL v3, 1,000 single-turn questions
        "bfcl_id": "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "bfcl_revision": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "wikitext_seqs": 64, "wikitext_len": 512,
    },
    "finetune": {
        "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
        "lr": 2.0e-4, "epochs": 1, "batch_size": 8, "grad_accum": 1, "max_len": 1280,
        "log_every": 20,
        "save_every": 200,                      # training state on disk, to continue after a disconnect
        "eval_base": False, "eval_after": False,     # slow Hugging Face scoring; `realcheck` scores both in vLLM instead
    },
    "eval": {"gen_batch": 32, "max_new_tokens": 256, "kl_batch": 2, "limit": None},   # limit: first n test examples
    # simulated only. The checkpoints that are really served come from scripts/quantize_llmcompressor.py
    "quantize": {"formats": ["nvfp4"], "export": [], "calib_batch": 1},
    "repair": {
        "format": "nvfp4",
        "sources": ["generic", "domain", "mined"],   # + "parasail" after `parasail gen-prompts`
        "steps": 300, "batch_size": 4, "seq_len": 1280, "lr": 1.0e-5, "warmup": 20,
        "loss_on": "all",                             # all | completion
        "export": True, "log_every": 25,
    },
    "real": {"gpu_mem": 0.80, "max_model_len": 4096, "checkpoints": "auto"},
    "kvcache": {
        "checkpoint": "ft_bf16",
        "dtypes": ["auto", "fp8"],
        "lengths": [4000, 12000, 28000],
        "traces_per_length": 30,
        "max_model_len": 32768, "gpu_mem": 0.85,
    },
    "bench": {
        "concurrency": [1, 4, 16, 32, 64],
        "requests_per_level": 64,               # at least; a level always runs 8 x concurrency requests
        "max_tokens": 64, "ignore_eos": True,   # same output length for every checkpoint, so speeds are comparable
        "port": 8011, "gpu_mem": 0.85, "max_model_len": 4096,
        "timeout_s": 300,
        # $/GPU-hour for cost estimates of LOCAL runs. null = unknown, and the report then shows no cost.
        # Parasail runs use the live price returned by its API.
        "gpu_price_per_hour": {"colab": None},
    },
    "parasail": {
        "api_base": "https://api.parasail.io/v1",
        "control_base": "https://api.parasail.io/api/v1",
        "prompt_model": "parasail-mistralaimistral-nemo",
        "prompt_price_per_m": {"input": 0.03, "output": 0.03},
        "n_generated_prompts": 1000, "gen_concurrency": 16,
        # --- money. See budget.py. $15 is also a constant in the code: a config value can only lower it.
        "max_total_dollars": 15.0,              # all runs together
        "balance_floor_dollars": 5.5,           # Parasail recharges the card when credit falls to $5: stop before that
        "max_dollars": 3.5,                     # one deployment, worst case
        "billing_round_minutes": 60,            # granularity is undocumented, so assume every started hour is billed
        "startup_minutes": 25, "test_minutes": 22,   # together with 10 min for stopping this stays under one hour
        "poll_seconds": 15,
        "min_same_output_rate": 0.9,            # local endpoint check must reach this before anything is deployed
        # Parasail refuses requests above its per-replica limit (HTTP 429): a new deployment accepted 16, not 32
        "eval_n": 200, "eval_concurrency": 8, "bench_concurrency": [1, 4, 8, 16], "bench_requests_per_level": 64,
        # heavier load within that limit: 8 requests at once that carry several prompts each (16, 64, 128 on the GPU)
        "batched_prompts": [16, 64, 128], "batched_requests": 8,
        "create_extra": {},                     # more fields for the create request, e.g. a higher request limit
    },
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


class Cfg(dict):
    """dict with attribute access and run-directory helpers."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v

    # ---- paths -------------------------------------------------------------
    @property
    def root(self) -> Path:
        p = Path(self["run_dir"]).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p

    def path(self, *parts) -> Path:
        p = self.root.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def ckpt(self, name) -> Path:
        return self.root / "ckpt" / name

    def result(self, name) -> Path:
        return self.path("results", f"{name}.json")

    def save_result(self, name, obj):
        p = self.result(name)
        if not name.endswith("_error"):
            self.result(f"{name}_error").unlink(missing_ok=True)      # an old failure is no longer true
        p.write_text(json.dumps(obj, indent=2, default=float))
        print(f"[saved] {p}")
        return p

    def load_result(self, name, default=None):
        p = self.result(name)
        return json.loads(p.read_text()) if p.exists() else default


def load_config(path=None, overrides=None) -> Cfg:
    user = {}
    if path:
        user = yaml.safe_load(Path(path).read_text()) or {}
    cfg = _merge(DEFAULTS, user)
    env_dir = os.environ.get("QG_RUN_DIR")
    if env_dir:
        cfg["run_dir"] = env_dir
    for item in overrides or []:          # --set a.b=value (wins over the file and QG_RUN_DIR)
        key, val = item.split("=", 1)
        node = cfg
        *parents, last = key.split(".")
        for p in parents:
            node = node.get(p) if isinstance(node, dict) else None
        if not isinstance(node, dict) or (last not in node and parents != ["bench", "gpu_price_per_hour"]):
            raise SystemExit(f"--set {key}: no such config value")
        v = yaml.safe_load(val)
        if isinstance(v, str):
            try:
                v = float(v)              # PyYAML reads 1e-5 as text
            except ValueError:
                pass
        node[last] = v
    return Cfg(cfg)
