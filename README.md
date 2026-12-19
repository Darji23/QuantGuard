# QuantGuard

**Does quantization break what a customer fine-tuned, and what does it save on a given GPU?**

I fine-tuned Qwen3-1.7B for tool calling, compressed it to FP8, INT4-GPTQ and INT4-AWQ, and measured accuracy, size and speed in vLLM on an
NVIDIA L4 and on a hosted H200 (Parasail).

**Main finding: the best format depends on the GPU.** For a single request, INT4-GPTQ generated tokens **2.17x** as fast as BF16 on the L4, and
no faster on the H200 (0.89x). It cost 1.05 points of accuracy, measured on the L4.

| GPU and load | Choose | Throughput against BF16 | Change in exact calls (xLAM) |
|---|---|---|---|
| L4, 1 to 16 parallel requests | **INT4-GPTQ** | 1.55x to 2.23x | -1.05 points |
| L4, 64 parallel requests | **FP8** | 1.35x | -1.10 points |
| H200, lowest cost | **FP8** | 1.09x to 1.11x (64 to 128 prompts) | -1.10 points (measured on the L4) |
| H200, highest accuracy | **BF16** | 1.00x | 0 |

## Use the models

The three models are public on Hugging Face. Each page has the results, the prompt format and the limits.

| Model | Best for | Weights | Exact calls (xLAM) | Model card |
|---|---|---|---|---|
| [qg-int4-gptq](https://huggingface.co/AbhishekDarji/qg-int4-gptq) | L4, 1 to 16 parallel requests | 1.35 GB | 85.30% | [card](model_cards/qg-int4-gptq.md) |
| [qg-fp8](https://huggingface.co/AbhishekDarji/qg-fp8) | L4 at 64 requests, H200 | 2.03 GB | 85.25% | [card](model_cards/qg-fp8.md) |
| [qg-bf16](https://huggingface.co/AbhishekDarji/qg-bf16) | Highest accuracy | 3.44 GB | 86.35% | [card](model_cards/qg-bf16.md) |

Start a server on a GPU:

```bash
pip install vllm==0.35.0
vllm serve AbhishekDarji/qg-int4-gptq
```

Then send it your tools and a question. Keep this system prompt: the models were trained with it, and the API's own `tools=` parameter was not tested.

```python
import json
from openai import OpenAI

tools = [{
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "parameters": {
        "city": {"description": "Name of the city.", "type": "str"},
        "unit": {"description": "celsius or fahrenheit.", "type": "str, optional", "default": "celsius"},
    },
}]
system = (
    "You are a function-calling assistant. You can call these tools:\n" + json.dumps(tools, ensure_ascii=False) + "\n\n"
    "Reply with ONLY a JSON list of tool calls, for example "
    '[{"name": "tool_name", "arguments": {"arg": "value"}}]. Reply [] if no tool fits.'
)
client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
answer = client.chat.completions.create(
    model="AbhishekDarji/qg-int4-gptq",
    messages=[{"role": "system", "content": system},
              {"role": "user", "content": "What is the weather in Paris and in Tokyo, in fahrenheit?"}],
    temperature=0,
    max_tokens=256,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(answer.choices[0].message.content)
```

The correct answer is
`[{"name": "get_weather", "arguments": {"city": "Paris", "unit": "fahrenheit"}}, {"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "fahrenheit"}}]`.

These are research models with one skill. Check every call before you run it. The weights are Apache 2.0, like Qwen3-1.7B. The training data (xLAM) is
CC BY 4.0, and its authors release it for research purposes only. INT4-AWQ is not published: it was less accurate than GPTQ at the same size.

## Results

**Exact call** means that every function name and every argument is right. CI is the 95% confidence interval. Changes are compared on the same
questions with McNemar's exact test.

### 1. Fine-tuning

| Test | Questions | Base | Fine-tuned (BF16) | Change (95% CI) | p |
|---|---|---|---|---|---|
| xLAM | 2,000 | 71.65% | **86.35%** | +14.70 (+12.9 to +16.4) | < 0.001 |
| xLAM, functions never seen in training | 1,000 | 71.70% | **85.30%** | +13.60 (+10.0 to +17.2)* | < 0.001 |
| BFCL | 1,000 | 88.10% | 89.30% | +1.20 (-0.9 to +3.3) | 0.294 |

The gain holds for functions that were never in the training data. BFCL, an independent benchmark, shows no significant change.
\* Treated as two independent samples, because the results are not stored per question for this subset. This makes the interval wider.

### 2. Accuracy and size after compression

vLLM 0.35.0 on an L4. p-values are Holm-adjusted for three comparisons.

|  | BF16 | FP8 | INT4-GPTQ | INT4-AWQ |
|---|---|---|---|---|
| Bits, weights / activations | 16 / 16 | 8 / 8 | 4 / 16 | 4 / 16 |
| Weights on disk | 3.44 GB | 2.03 GB (-41%) | 1.35 GB (-61%) | 1.35 GB (-61%) |
| **xLAM**, exact calls | 86.35% | 85.25% | 85.30% | 83.90% |
| Change in points (95% CI) | - | -1.10 (-1.7 to -0.5) | -1.05 (-1.8 to -0.3) | -2.45 (-3.4 to -1.5) |
| Calls broken / fixed | - | 29 / 7 | 38 / 17 | 70 / 21 |
| Adjusted p | - | < 0.001 | 0.006 | < 0.001 |
| **BFCL**, exact calls | 89.30% | 89.50% | 89.10% | 86.90% |
| Change in points (95% CI) | - | +0.20 (-0.6 to +1.0) | -0.20 (-1.2 to +0.8) | -2.40 (-3.9 to -0.9) |
| Adjusted p | - | 1.000 | 1.000 | 0.006 |

- All three formats lose accuracy on xLAM. Only AWQ also loses on BFCL.
- GPTQ beats AWQ at the same size: +1.40 points on xLAM (p = 0.009) and +2.20 on BFCL (p = 0.006). Both used the same tool, calibration data and
  symmetric 4-bit format. An asymmetric format was not tested and may suit AWQ better.
- General text did not predict this: on WikiText, AWQ picked the same next token as BF16 more often than GPTQ (83.4% against 82.4%).

### 3. Speed on the L4

Output tokens per second, 64 tokens per request. In brackets: relative to BF16.

| Parallel requests | BF16 | FP8 | INT4-GPTQ | INT4-AWQ |
|---|---|---|---|---|
| 1 | 62 | 95 (1.54x) | 138 (2.23x) | 138 (2.23x) |
| 4 | 227 | 332 (1.46x) | 446 (1.96x) | 446 (1.96x) |
| 16 | 656 | 901 (1.37x) | 1,018 (1.55x) | 1,024 (1.56x) |
| 32 | 936 | 1,214 (1.30x) | 1,283 (1.37x) | 1,284 (1.37x) |
| 64 | 1,121 | 1,514 (1.35x) | 1,416 (1.26x) | 1,445 (1.29x) |
| p95 wait for the first token, 64 requests | 1.69 s | 0.82 s | 1.36 s | 1.01 s |

INT4 is the fastest up to 32 requests, where INT4-GPTQ is 6% ahead of FP8. At 64, FP8 leads INT4-GPTQ by 7% and has the shortest wait.

### 4. Speed on the H200

Output tokens per second on one Parasail H200 at $3.25 per hour, network included. In brackets: relative to BF16.

| Load | BF16 | FP8 | INT4-GPTQ |
|---|---|---|---|
| 1 request | 175 | 187 (1.07x) | 168 (0.96x) |
| 4 requests | 666 | 711 (1.07x) | 639 (0.96x) |
| 8 requests | 1,248 | 1,295 (1.04x) | 1,224 (0.98x) |
| 64 prompts (8 requests x 8) | 7,337 | 7,973 (1.09x) | 6,927 (0.94x) |
| 128 prompts (8 requests x 16) | 10,215 | 11,334 (1.11x) | 9,571 (0.94x) |
| Cost per 1M output tokens, 128 prompts | $0.088 | $0.080 | $0.094 |
| Exact calls, 200 xLAM questions | 87.0% | 86.5% | 85.5% |

- FP8 is the fastest at every load, INT4-GPTQ the slowest.
- Each version had one full run. As a measure of the noise, two BF16 runs at 16 requests differed by 9% (1,997 and 2,183 tokens/s), which is
  as large as most gaps in this table. Only the order is consistent.
- 200 questions confirm that the hosted models work. They are too few to compare accuracy.
- 16 requests are left out: the host refused 8 of 128 for FP8 and 2 of 128 for INT4-GPTQ.

### 5. L4 against H200

| Speed relative to BF16 on the same GPU | L4 | H200 |
|---|---|---|
| FP8, time per token, 1 request | **1.45x** | 1.09x |
| INT4-GPTQ, time per token, 1 request | **2.17x** | 0.89x |
| FP8, throughput, 64 at once | **1.35x** | 1.09x |
| INT4-GPTQ, throughput, 64 at once | **1.26x** | 0.94x |
| *BF16 itself, 1 request* | 14.8 ms per token | 2.1 ms per token |
| *BF16 itself, 64 at once* | 1,121 tokens/s | 7,337 tokens/s |

- Compression helps much more on the L4. INT4-GPTQ has no speed advantage on the H200.
- Likely reason, not measured: by specification, an L4 reads memory at 300 GB/s and an H200 at 4,800 GB/s. On the L4, reading the weights limits the speed, so
  smaller weights help. On the H200 this model is too small for that.
- Time per token is the median after the first token, so it leaves out the network. It differs slightly from the tokens per second above, which
  include the wait for the first token.
- 64 at once means 64 requests on the L4, and 8 requests with 8 prompts each on the H200.

### 6. FP8 KV cache

BF16 model on the L4. The model must repeat a tracking number from earlier in a synthetic conversation.

| KV cache | Capacity | Short (about 4k tokens) | Medium (about 12k) | Long (up to 24.8k) | Total |
|---|---|---|---|---|---|
| BF16 | 131,584 tokens | 30 / 30 | 29 / 30 | 25 / 30 | 84 / 90 |
| FP8 | 248,832 tokens | 30 / 30 | 29 / 30 | 24 / 30 | 83 / 90 |

The FP8 cache holds 1.89x as many tokens and failed on one more conversation. 90 conversations are too few to rule out a loss of several points.

All tables: [REPORT.md](qg_full/report/REPORT.md). Raw data: [results](qg_full/results).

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

- One model, one fine-tune, one random seed, one skill. Other models and GPUs can give another answer.
- Each speed was measured once, and belongs to that GPU.
- FP8 scored 85.25%, 85.70% and 85.95% on the same 2,000 questions in three runs, so its loss is 0.4 to 1.1 points.
- Batched requests measure the throughput of the GPU, not what that many separate users would experience.
- BFCL uses my implementation of its rules and my prompt. These are not official leaderboard scores.
- The FP8 KV cache had no calibrated scales and was not tested together with a compressed model.
- Function calls are compared with the expected ones, never executed.

More: [RUNBOOK.md](RUNBOOK.md) for the next checkpoint.
