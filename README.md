# QuantGuard

**Does quantization break what the customer fine-tuned?**

A customer fine-tunes an LLM for one skill (here: tool calling) and wants to serve it cheaply. QuantGuard:

1. builds that **customer checkpoint**: a LoRA fine-tune of Qwen3-1.7B on all usable xLAM function-calling examples,
2. makes real **FP8, INT4-AWQ and INT4-GPTQ** checkpoints with llm-compressor,
3. measures in **vLLM** what each one does to the skill, on held-out xLAM questions (half of them with functions never seen in
   training) and on a second, independent test (**BFCL**), always compared with **BF16** on the same questions,
4. tests an **FP8 KV cache** on long multi-turn agent traces,
5. **load-tests** every checkpoint, and confirms the result on **Parasail dedicated GPUs** with a hard spending cap,
6. writes everything to `report/REPORT.md` with charts, confidence intervals and paired significance tests.

| Version | Weights / activations | How it is measured |
|---|---|---|
| **BF16** (baseline) | 16 / 16 bit | vLLM |
| **FP8** (`fp8_ct`) | 8 / 8 bit | vLLM |
| **INT4-AWQ**, **INT4-GPTQ** (W4A16) | 4 / 16 bit | vLLM; same format, tool and calibration data, so only the method differs |
| NVFP4 | 4 / 4 bit | simulated accuracy only (native kernels need an NVIDIA Blackwell GPU) |

Optional, for a format that loses accuracy: **repair** by quantization-aware distillation on unlabeled data (`repair`).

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
| `configs/default.yaml` | the full run (Qwen3-1.7B, Colab L4) |
| `notebooks/QuantGuard_Colab.ipynb` | runs everything on Colab, cell by cell |
| `scripts/quantize_llmcompressor.py` | makes the served checkpoints: FP8, INT4-AWQ, INT4-GPTQ |
| `tests/` | CPU smoke test with a tiny random model, stub vLLM and fake servers |
| `RUNBOOK.md`, `FAILURES.md` | how to deploy the next checkpoint; your log of what broke |

## What you need

- **Google Colab with an L4** (24 GB): native BF16 and FP8, and vLLM's INT4 kernels. Not a T4 (no BF16) or A100 (no FP8).
  Only the optional `repair` stage needs more memory (about 50-60 GB).
- **Hugging Face token** with the [xLAM dataset](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)
  terms accepted (open the page while logged in and click "Agree"). The token also needs **write** access if you
  push checkpoints for Parasail.
- **Hugging Face read-only token** (`HF_READ_TOKEN`) for the Parasail steps.
- **Parasail API key** (https://www.saas.parasail.io/keys) for the Parasail steps.

## How to run (Colab L4)

Open `notebooks/QuantGuard_Colab.ipynb` in Colab (File > Open notebook > GitHub) and run the cells in order. The same steps as
commands:

```bash
pip install vllm && pip install "nvidia-modelopt[hf]" peft datasets accelerate httpx pyyaml       # then restart the session
export HF_TOKEN=... QG_RUN_DIR=/content/drive/MyDrive/qg_full

python -m quantguard prepare                                    # data splits + BFCL, leak-checked
python -m quantguard finetune                                   # hours; run it again after a disconnect and it continues
python -m quantguard realcheck --checkpoints base ft_bf16       # did fine-tuning work?

python -m quantguard calib                                      # unlabeled calibration data for AWQ and GPTQ
for m in fp8 awq gptq; do /content/llmc/bin/python scripts/quantize_llmcompressor.py $m $QG_RUN_DIR; done   # own environment
python -m quantguard realcheck --checkpoints fp8_ct int4_awq int4_gptq
python -m quantguard ptq                                        # NVFP4, simulated
python -m quantguard kvcache
for c in ft_bf16 fp8_ct int4_awq int4_gptq; do python -m quantguard bench --ckpt $c --with-eval; done
python -m quantguard report                                     # -> <run_dir>/report/REPORT.md
```

Every stage saves its results to `<run_dir>/results/*.json`, so you can stop and continue in a new session. Keep `run_dir` on
Google Drive. Training saves its state every 200 steps.

Override any config value from the command line, for example a quick test run:
`python -m quantguard --set eval.limit=100 --set repair.steps=100 repair --sources domain`.
Options go before the command. Data splits are frozen per `run_dir`: changing a `data.*` value needs a new `run_dir`.

## Data rules

- Every query is used once. Case, punctuation and numbers are ignored when looking for repeats.
- Training, calibration and repair queries that closely resemble a dev, test or BFCL query are dropped (word overlap >= 0.8).
- Training uses **every** example that is left after these rules and the splits below. The report lists how many rows each rule
  removed.
- BFCL is protected too: no training query resembles one of its 1,000 questions.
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
| Data and leakage controls | Which rows were used, which were not, and why |
| 1. Customer checkpoint | Did fine-tuning teach the skill, also for unseen functions and on BFCL? |
| 2. Simulated quality | What would NVFP4 do to the skill, and which tokens break first? |
| 3. QAD sources (optional) | Which **unlabeled** data repairs the skill best? |
| 4. Real low-bit checkpoints | Size and accuracy of FP8, INT4-AWQ and INT4-GPTQ against BF16 on two tests. Does the INT4 method matter? Does BF16 in vLLM match Hugging Face? |
| 5. KV cache | Does an FP8 KV cache lose early tool results in long traces, and how much more context fits? |
| 6. Serving | Throughput, TTFT and TPOT (p50 / p95 / p99) under concurrency, and cost when a GPU price is given |
| 7. Endpoint checks | Does the server's chat template give the same answers as the template we trained with? |
| 8. Parasail | Startup time, minutes billed and approximate cost per deployment |

## Tests (CPU, no downloads, no money)

`python -m pytest -q tests/test_logic.py` checks the leakage rules, the statistics and the spending guard, including crashes,
failed pauses and a killed program, against a fake Parasail.

`bash tests/smoke_test.sh` runs every stage with a tiny random model, synthetic data, a stub vLLM and fake
OpenAI/Parasail servers. It checks the plumbing and the values (`tests/check_smoke.py`), not model quality. NVFP4 fake quantization in
ModelOpt needs CUDA, so on CPU that format fails cleanly and the run continues.

## Notes and limits

- **BFCL** scores use our implementation of its single-turn rules and our own prompt format. They are for comparing these
  checkpoints with each other, not with the official leaderboard.
- **Speed numbers** belong to the GPU they were measured on. The report names it; don't compare across GPUs.
- **KV cache** uses vLLM's runtime `kv_cache_dtype` without calibrated KV scales. `nvfp4` KV cache needs a recent vLLM
  on Blackwell; where it isn't supported the stage records the error and moves on.
- **TTFT through Parasail includes network latency** from Colab to Parasail. Compare Parasail runs with each other,
  and compare local runs with each other.
- **Dedicated concurrency limits:** a deployment's "max concurrent connections per replica" setting can queue or reject
  requests at high concurrency. Errors are counted in the load-test table.
- Single GPU only: no tensor parallelism, no AMD, no SGLang yet. Good next steps.
