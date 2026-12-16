# QuantGuard

**Does quantization break what the customer fine-tuned?**

A customer fine-tunes an LLM for one skill (here: tool calling) and wants to serve it cheaply. QuantGuard:

1. builds that **customer checkpoint** (LoRA fine-tune of Qwen3-1.7B on xLAM function calling),
2. quantizes it to **FP8, NVFP4 and INT4-AWQ** with NVIDIA ModelOpt and measures **skill damage vs general damage**,
   down to *which answer tokens break first* (JSON syntax, function names, argument keys, strings, numbers),
3. **repairs** it with **QAD** (quantization-aware distillation) using only **unlabeled** data, comparing
   generic text, domain prompts, label-free **mined failures**, and prompts generated on Parasail,
4. checks the exported checkpoints on **real vLLM kernels** (and that BF16 behaves the same in vLLM as in HF),
5. tests **FP8 / NVFP4 KV cache** on long multi-turn agent traces (does the model still recall a tool result from
   many turns ago?),
6. **load-tests** the checkpoints locally and on **Parasail dedicated GPUs** (TTFT, TPOT, p99, $/1M tokens),
   with a hard spending cap,
7. writes everything to `report/REPORT.md` with charts.

```
customer checkpoint ──► PTQ (fp8 / nvfp4 / int4_awq) ──► skill vs general damage, token-role KL
        │                         │
        │                         └──► QAD repair (generic | domain | mined | parasail prompts) ──► export
        ▼
  real vLLM kernels ◄── exported checkpoints ──► KV-cache test (auto | fp8 | nvfp4)
        │
        └──► load test: local vllm serve + Parasail dedicated ──► $/1M tokens ──► REPORT.md
```

## Repository layout

| Path | What it is |
|---|---|
| `quantguard/cli.py` | command line: `python -m quantguard [options] <command>` |
| `quantguard/data.py` | xLAM / synthetic tool-calling data, labelled answer serialization, long agent traces |
| `quantguard/finetune.py` | stage 1: LoRA fine-tune, merged to BF16 (`ckpt/ft_bf16`) |
| `quantguard/ptq.py`, `quant.py` | stage 2: ModelOpt PTQ, evaluation, export |
| `quantguard/scoring.py` | tool-call scoring, confidence intervals, paired significance tests |
| `quantguard/metrics.py` | token-role KL, general KL / perplexity |
| `quantguard/provenance.py` | ids that tie every checkpoint and result to its source model and data |
| `quantguard/repair.py` | stage 3: QAD with different unlabeled data sources |
| `quantguard/realcheck.py`, `vllm_worker.py`, `vllm_run.py` | stage 4: real kernels in vLLM, in a subprocess |
| `quantguard/kvcache.py` | stage 5: KV-cache dtype test on long traces |
| `quantguard/bench.py` | stage 6: load testing + chat-template check against any OpenAI-compatible endpoint |
| `quantguard/parasail.py`, `parasail_api.py` | Parasail: free checks, push to HF, deploy → test → confirmed stop |
| `quantguard/budget.py`, `watchdog.py` | the hard spending cap, and the process that stops a deployment if the program dies |
| `quantguard/report.py` | stage 7: `report/REPORT.md` + charts |
| `configs/default.yaml` | the full run (Qwen3-1.7B, Colab G4) |
| `notebooks/QuantGuard_Colab_G4.ipynb` | runs everything on Colab, cell by cell |
| `scripts/fp8_llmcompressor.py` | optional FP8 checkpoint in compressed-tensors format (Parasail's FP8 guide) |
| `tests/` | CPU smoke test with a tiny random model, stub vLLM and fake servers |
| `RUNBOOK.md`, `FAILURES.md` | how to deploy the next checkpoint; your log of what broke |

## What you need

- **Google Colab with a G4 runtime** (RTX PRO 6000 Blackwell, 96 GB). NVFP4 runs natively only on Blackwell.
  An A100 or L4 works for everything except native NVFP4 (vLLM falls back to slower kernels, and the report flags it).
- **Hugging Face token** with the [xLAM dataset](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)
  terms accepted (open the page while logged in and click "Agree"). The token also needs **write** access if you
  push checkpoints for Parasail.
- **Hugging Face read-only token** (`HF_READ_TOKEN`) for the Parasail steps.
- **Parasail API key** (https://www.saas.parasail.io/keys) for the Parasail steps.

## How to run (Colab G4)

The easiest path is the notebook: upload `QuantGuard.zip` to Colab, open `notebooks/QuantGuard_Colab_G4.ipynb`
and run the cells in order. The same steps as commands:

```bash
# 0. install (vLLM first: it brings its own PyTorch), then restart the Colab session once
pip install vllm
pip install "nvidia-modelopt[hf]" peft datasets accelerate httpx pyyaml
cd /content/quantguard
export HF_TOKEN=...            # Colab: from the Secrets panel
export HF_READ_TOKEN=...       # separate, read-only: the one Parasail gets
export PARASAIL_API_KEY=...

# 1. data + customer checkpoint                                   (~30 min)
python -m quantguard prepare
python -m quantguard finetune

# 2. PTQ: fp8, nvfp4, int4_awq + export fp8/nvfp4                 (~20 min)
python -m quantguard ptq

# 3. QAD repair: generic, domain, mined                            (~60 min)
python -m quantguard repair --sources generic domain mined

# deployable FP8 in the format Parasail documents (separate environment, see the script)
python scripts/fp8_llmcompressor.py <run_dir>/ckpt/ft_bf16 <run_dir>/ckpt/fp8_ct

# 4-5. real kernels and KV cache in vLLM                           (~30 min)
python -m quantguard realcheck
python -m quantguard kvcache

# 6. local load tests on the G4 (one server at a time)             (~15 min)
python -m quantguard bench --ckpt ft_bf16 --with-eval
python -m quantguard bench --ckpt fp8 --with-eval
python -m quantguard bench --ckpt nvfp4 --with-eval
python -m quantguard bench --ckpt fp8_ct --with-eval

# 7. report
python -m quantguard report        # -> <run_dir>/report/REPORT.md
```

Times are rough estimates for Qwen3-1.7B on a G4. Every stage saves its results to `<run_dir>/results/*.json`,
so you can stop and continue in a new session. Point `run_dir` at Google Drive (the notebook shows how) so a
Colab reset doesn't wipe the checkpoints.

Override any config value from the command line, for example a quick test run:
`python -m quantguard --set eval.limit=100 --set repair.steps=100 repair --sources domain`.
Options go before the command. Data splits are frozen per `run_dir`: changing a `data.*` value needs a new `run_dir`.

## Data rules

- Every query is used once. Case, punctuation and numbers are ignored when looking for repeats.
- Training, calibration and repair queries that closely resemble a dev or test query are dropped (word overlap >= 0.8).
- 10% of the functions are held out. They appear only in the "unseen functions" half of test, not even as an available
  tool elsewhere. Seen and unseen accuracy are reported separately.
- Calibration and repair never see gold answers: those are deleted from their splits, and the BF16 model's own answers
  are used instead.
- Choices (for example the best repair source) are made on `dev`. `test` is only reported, with 95% intervals and paired
  tests corrected for the number of comparisons.
- The rules are checked again by separate code on every build (`check_splits`), and a model trained on other splits is
  refused.

## Parasail: one shot with $15

**Before anything else, look at the billing page.** According to Parasail's docs (read December 2026), adding a card to a
new account charges **$25**, and when the credit falls to **$5** the card is charged again up to $25. So with $15 of
credit only about $9.50 can be spent safely. The code enforces exactly that: cap = min($15, credit - $5.50).

```bash
# 0. free: tell the guard how much credit the dashboard shows (once; the record can't be reset)
python -m quantguard parasail budget --init-balance 15

# 1. free: push (private repos), then run every check without creating anything
python -m quantguard parasail push --ckpt ft_bf16 --model <you>/qg-bf16
python -m quantguard parasail push --ckpt fp8_ct  --model <you>/qg-fp8
python -m quantguard parasail run --model <you>/qg-bf16 --ckpt ft_bf16 --device H100 --label bf16-h100 --dry-run
python -m quantguard parasail run --model <you>/qg-fp8  --ckpt fp8_ct  --device H100 --label fp8-h100  --dry-run

# 2. PAID, one at a time. Look at the dashboard after each one.
python -m quantguard parasail run --model <you>/qg-bf16 --ckpt ft_bf16 --device H100 --label bf16-h100
python -m quantguard parasail run --model <you>/qg-fp8  --ckpt fp8_ct  --device H100 --label fp8-h100

# if anything looks wrong: stop by id, or use the dashboard
python -m quantguard parasail pause --id <deployment id>
```

| Item | Worst case at $2.75/h |
|---|---|
| BF16 on H100 | $2.75 |
| FP8 on the same GPU type | $2.75 |
| **Planned total** | **$5.50** |
| Left under the $9.50 cap for one repeat | $4.00 |

Worst case means: every started hour is billed in full (the docs don't give the granularity) and each run uses its whole
57-minute limit. The live price comes from Parasail's API, and a run with an unknown price is refused.

What protects the money:

1. a run is refused until the *same* checkpoint passed `realcheck` and an error-free `bench --with-eval` locally;
2. the worst case is reserved in `<run_dir>/parasail_ledger.json` before anything is created;
3. Parasail's own timer pauses the deployment 24 minutes after it comes online;
4. the program stops it after the tests or any error, and repeats until Parasail reports OFFLINE. If pausing doesn't work
   it **deletes** the deployment;
5. a watchdog process does the same if the program is killed;
6. the next run is blocked until the last one is confirmed stopped.

**Not covered:** if the whole Colab machine disappears while a deployment is still *starting*, only the dashboard can stop
it. Keep the dashboard open during a paid run. The guard also can't see spending done outside this tool.

Use a separate, fine-grained **read-only** Hugging Face token for Parasail (`HF_READ_TOKEN`), because its API takes the
token in the URL. Revoke it afterwards.

## Reading the report

| Section | The question it answers |
|---|---|
| 1. Customer checkpoint | Did the fine-tune actually teach the skill? (base vs fine-tuned exact-call accuracy) |
| 2. Skill vs general | Does the skill drop faster than general ability? (paired change in exact calls, next to general KL) |
| 2. Token roles | Which tokens break first: syntax, function names, argument keys, strings, numbers? |
| 3. QAD sources | Which **unlabeled** data repairs the skill best for the same training budget? |
| 4. Real kernels | Do real FP8/NVFP4 kernels match the simulation? Did anything fall back to Marlin / emulation? Does BF16 in vLLM match HF? |
| 5. KV cache | Does an FP8 / NVFP4 KV cache lose early tool results in long traces, and how much more context fits? |
| 6. Serving | Throughput, TTFT and TPOT (p50 / p95 / p99) under concurrency, and $/1M output tokens |
| 7. Endpoint checks | Does the server's chat template give the same answers as the template we trained with? |
| 8. Parasail | Startup time, minutes billed and approximate cost per deployment |

## Tests (CPU, no downloads, no money)

`python -m pytest -q tests/test_logic.py` checks the leakage rules, the statistics and the spending guard, including crashes,
failed pauses and a killed program, against a fake Parasail.

`bash tests/smoke_test.sh` runs every stage with a tiny random model, synthetic data, a stub vLLM and fake
OpenAI/Parasail servers. It checks the plumbing and the values (`tests/check_smoke.py`), not model quality. NVFP4 fake quantization in
ModelOpt needs CUDA, so on CPU that format fails cleanly and the run continues.

## Notes and limits

- **INT4-AWQ** is evaluated in simulation only. ModelOpt's INT4-AWQ export targets TensorRT-LLM; serving it in vLLM
  needs a GPTQ/AWQ checkpoint from another tool.
- **KV cache** uses vLLM's runtime `kv_cache_dtype` without calibrated KV scales. `nvfp4` KV cache needs a recent vLLM
  on Blackwell; where it isn't supported the stage records the error and moves on.
- **TTFT through Parasail includes network latency** from Colab to Parasail. Compare Parasail runs with each other,
  and compare local runs with each other.
- **Dedicated concurrency limits:** a deployment's "max concurrent connections per replica" setting can queue or reject
  requests at high concurrency. Errors are counted in the load-test table.
- Single GPU only: no tensor parallelism, no AMD, no SGLang yet. Good next steps.
