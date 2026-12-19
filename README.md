# QuantGuard

**Does quantization break what a customer fine-tuned, and what does it save on a given GPU?**

I fine-tuned Qwen3-1.7B for tool calling, made FP8, INT4-AWQ and INT4-GPTQ versions of it, and measured accuracy, size and speed in
vLLM on an NVIDIA L4 and on a hosted H200 (Parasail).

**Main finding: the right format depends on the GPU and the traffic.** The same INT4-GPTQ model was **2.2x faster** than BF16 for a
single user on an L4, and **no faster** on an H200. It cost about one point of
accuracy, measured on the L4.

| Situation | Recommendation | Why |
|---|---|---|
| L4, up to about 16 parallel requests | **INT4-GPTQ** | 1.6-2.2x the throughput of BF16, 61% smaller |
| L4, around 64 parallel requests | **FP8** | 1.35x the throughput of BF16 and the shortest waits |
| H200, cost matters most | **FP8** | about 10% more throughput |
| H200, accuracy matters most | **BF16** | this model is too small to gain much from compression there |

## Results

### Fine-tuning taught the skill, also for new functions

Exact calls: the right function with every argument right. 95% confidence intervals in brackets.

| | Base model | Fine-tuned (BF16) |
|---|---|---|
| xLAM test, 2,000 questions | 71.7% (69.6-73.6) | **86.4%** (84.8-87.8) |
| of these, functions never seen in training | 71.7% | **85.3%** |
| BFCL, 1,000 questions (independent benchmark) | 88.1% | 89.3% (no significant change) |

### What compression costs and saves

Measured in vLLM 0.35.0 on one L4.

| | BF16 | FP8 | INT4-GPTQ | INT4-AWQ |
|---|---|---|---|---|
| Exact calls, xLAM | **86.4%** | 85.2% | 85.3% | 83.9% |
| Change (95% interval) | | -1.1 (-1.7 to -0.5) | -1.1 (-1.8 to -0.3) | -2.5 (-3.4 to -1.5) |
| Exact calls, BFCL | 89.3% | 89.5% | 89.1% | 86.9% |
| Size of the weights | 3.44 GB | 2.03 GB | **1.35 GB** | **1.35 GB** |
| Tokens/s, 1 request | 62 | 95 | **138** | **138** |
| Tokens/s, 16 parallel | 656 | 901 | **1,018** | **1,024** |
| Tokens/s, 64 parallel | 1,121 | **1,514** | 1,416 | 1,445 |

- All three xLAM drops are statistically significant. On BFCL only AWQ's is.
- **At the same 4-bit size, the method matters.** GPTQ beat AWQ on both tests (+1.4 points, p = 0.009; +2.2 points, p = 0.006). Both used
  the same tool, calibration data and symmetric number format. AWQ may do better with an asymmetric one.
- **A general text metric would have picked the wrong one.** On WikiText, AWQ agreed with the original slightly more often than GPTQ
  (83.4% against 82.4% of top-1 tokens), yet it lost more of the skill.

### The same models on a hosted H200

One Parasail dedicated H200 at $3.25 per hour. The second and third rows use requests that carry several prompts each.

| | BF16 | FP8 | INT4-GPTQ |
|---|---|---|---|
| Time per token, 1 request | 2.1 ms | **1.9 ms** | 2.3 ms |
| Tokens/s, 64 prompts at once | 7,337 | **7,973** | 6,927 |
| Tokens/s, 128 prompts at once | 10,215 | **11,334** | 9,571 |
| Cost per 1M output tokens, at 128 | $0.088 | **$0.080** | $0.094 |
| Exact calls, 200 questions | 87.0% | 86.5% | 85.5% |

One full run per version. BF16 at 16 parallel requests differed by 9% between two runs, so treat gaps below about 10% as ties.

### Longer conversations in the same memory

Storing the KV cache in FP8 raised its capacity from 131,584 to 248,832 tokens (**1.9x**). The model still found a tracking number from
earlier in the conversation in 83 of 90 long traces, against 84 of 90 with the normal cache.

Full report with all tables: [REPORT.md](qg_full/report/REPORT.md). Raw data: [results](qg_full/results).

## How the test stays honest

- **No leakage.** Repeated questions are used once. Training and calibration questions that resemble a test question are dropped. 354
  functions are kept out of training completely. From 60,000 xLAM rows this leaves 34,822 for training.
- **Separate roles.** Choices are made on a dev set. The test sets are only reported.
- **Paired statistics.** All versions answer the same questions, compared with McNemar's exact test, corrected for multiple comparisons.
- **No labels in calibration.** GPTQ and AWQ are calibrated with the fine-tuned model's own answers.
- **Traceable results.** Every result stores the id of the model and data it came from. Mismatched results are ignored, and a model that was
  not tested locally can't be deployed.

## Run it

The easiest way is [the Colab notebook](notebooks/QuantGuard_Colab.ipynb): open it from GitHub in Colab and run one cell at a time.

### 1. Set up

You need an **L4** runtime (24 GB, native FP8) with about 10 GB free on Google Drive, and a Hugging Face token whose account accepted the
[xLAM terms](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k).

```bash
git clone https://github.com/Darji23/QuantGuard.git /content/quantguard
cd /content/quantguard
pip install vllm==0.35.0
pip install "nvidia-modelopt[hf]==0.49.0" peft==0.22.0 datasets==5.0.1 accelerate httpx pyyaml pytest aiohttp
# restart the Colab session once, then:
export HF_TOKEN=...                                   # from Colab Secrets, never in a file
export QG_RUN_DIR=/content/drive/MyDrive/qg_full      # all data, models and results go here
```

### 2. Check the code (CPU, no downloads, no money)

```bash
python -m pytest -q tests/test_logic.py
bash tests/smoke_test.sh                              # must end with SMOKE TEST PASSED
```

### 3. Fine-tune (about 2 hours)

```bash
python -m quantguard prepare                          # leak-checked data splits and BFCL
python -m quantguard finetune                         # after a disconnect, run it again: it continues
python -m quantguard realcheck --checkpoints base ft_bf16
```

### 4. Compress

llm-compressor needs its own environment.

```bash
python -m quantguard calib
pip install virtualenv && virtualenv /content/llmc
/content/llmc/bin/pip install llmcompressor==0.16.0
/content/llmc/bin/python scripts/quantize_llmcompressor.py fp8  $QG_RUN_DIR
/content/llmc/bin/python scripts/quantize_llmcompressor.py awq  $QG_RUN_DIR
/content/llmc/bin/python scripts/quantize_llmcompressor.py gptq $QG_RUN_DIR
```

### 5. Measure accuracy, memory and speed

```bash
python -m quantguard realcheck --checkpoints fp8_ct int4_awq int4_gptq
python -m quantguard kvcache
python -m quantguard bench --ckpt ft_bf16   --with-eval
python -m quantguard bench --ckpt fp8_ct    --with-eval
python -m quantguard bench --ckpt int4_awq  --with-eval
python -m quantguard bench --ckpt int4_gptq --with-eval
python -m quantguard report                           # writes $QG_RUN_DIR/report/REPORT.md
```

### 6. Test on Parasail (optional, costs money)

A CPU runtime is enough. Set `PARASAIL_API_KEY`, and `HF_READ_TOKEN`: a separate read-only token, because Parasail's API takes it in the URL.

```bash
pip install transformers==5.23.0 httpx pyyaml matplotlib

# free: record your credit (once), upload to private repos, run every check
python -m quantguard parasail budget --init-balance <dollars>
python -m quantguard parasail push --ckpt ft_bf16   --model <you>/qg-bf16
python -m quantguard parasail push --ckpt fp8_ct    --model <you>/qg-fp8
python -m quantguard parasail push --ckpt int4_gptq --model <you>/qg-int4-gptq
LIMITS="--set parasail.startup_minutes=10 --set parasail.test_minutes=10 --set parasail.billing_round_minutes=15"
python -m quantguard $LIMITS parasail run --model <you>/qg-bf16 --ckpt ft_bf16 --device H200 --label bf16-h200 --dry-run

# paid: one at a time, with the dashboard open. Asks before it starts.
python -m quantguard $LIMITS parasail run --model <you>/qg-bf16      --ckpt ft_bf16   --device H200 --label bf16-h200
python -m quantguard $LIMITS parasail run --model <you>/qg-fp8       --ckpt fp8_ct    --device H200 --label fp8-h200
python -m quantguard $LIMITS parasail run --model <you>/qg-int4-gptq --ckpt int4_gptq --device H200 --label gptq-h200

# emergency stop
python -m quantguard parasail pause --id <deployment id>
```

**Spending guard.** The worst case is reserved before anything is created, and all runs together can't pass $15. Every deployment is stopped
until Parasail reports it offline, also after a crash, and a separate process does the same if the program is killed. If Colab disappears
while a deployment is still starting, only the dashboard can stop it. Parasail's docs say that a card is charged again when the credit
falls to $5, so check the billing page first.

### Optional stages

`ptq` measures simulated NVFP4, and `repair` recovers lost accuracy by distillation without labels (needs about 50-60 GB of GPU memory).
Neither is part of the results above: GPTQ was a cheaper fix for AWQ's loss than retraining. Options such as `--set eval.limit=100` go before
the command.

## Limits

- One model, one fine-tune, one random seed and one skill. Larger models will gain more from compression on a large GPU.
- Speeds were measured once per version and belong to that GPU.
- FP8 scored between 85.2% and 86.0% in three runs, so its loss is about 0.4 to 1.1 points.
- Parasail refused some requests at 32 or more in parallel, so heavier load was tested with batched requests. That measures the GPU, not the
  experience of that many users.
- BFCL is scored with my implementation of its rules and my prompt, not the official leaderboard.
- The FP8 KV cache ran without calibrated scales, on synthetic conversations, with BF16 weights.
- Generated calls are compared with the expected ones, never executed.

More: [RUNBOOK.md](RUNBOOK.md) for the next checkpoint.
