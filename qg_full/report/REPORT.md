# QuantGuard report

Base model: `Qwen/Qwen3-1.7B` | data: `xlam` | run dir: `/content/drive/MyDrive/qg_full`

## Data and leakage controls

- Split sizes: {'train': 34822, 'calib': 256, 'qad_pool': 1200, 'dev': 500, 'test': 2000, 'bfcl': 1000}, from 60000 rows with 54898 unique queries.
- Not used: 5102 repeats, 1038 near-duplicates of evaluation queries, 1116 too long, and the 14966 rows that touch a held-out function (some of these form the unseen half of test).
- BFCL is an independent second test. 21 of its function names also occur in the training data; its queries do not.
- Repeated queries are used once (case, punctuation and numbers ignored). 1038 near-duplicates of dev / test queries were kept out of the other splits.
- 354 functions are held out: they appear only in the "unseen functions" part of test, never in training, calibration or repair data.
- Calibration and repair use the BF16 model's own answers; gold answers of those splits are deleted.
- Choices are made on dev. Test is only reported.

## 1. The customer checkpoint (LoRA fine-tune for tool calling)

| model | valid JSON | right function | exact call (95% CI) | exact, seen functions | exact, unseen functions | BFCL exact (95% CI) |
|---|---|---|---|---|---|---|
| base | 96.5% | 93.5% | 71.7% (69.6-73.6) | 71.6% | 71.7% | 88.1% (85.9-90.0) |
| fine-tuned | 99.3% | 98.5% | 86.4% (84.8-87.8) | 87.4% | 85.3% | 89.3% (87.2-91.1) |

Change in exact calls compared with the base model, on the same 2000 test examples (McNemar's exact test; p-values Holm-adjusted for the number of rows):

| config | change | 95% interval | calls broken | calls fixed | adjusted p | conclusion |
|---|---|---|---|---|---|---|
| fine-tuned | +14.7 pts | +12.9 to +16.4 | 34 | 328 | 0.000 | better |

"No difference shown" is not proof of equality: the interval says how large a loss is still possible.

Change in exact calls compared with the base model, on the same 1000 BFCL questions (McNemar's exact test; p-values Holm-adjusted for the number of rows):

| config | change | 95% interval | calls broken | calls fixed | adjusted p | conclusion |
|---|---|---|---|---|---|---|
| fine-tuned | +1.2 pts | -0.9 to +3.3 | 49 | 61 | 0.294 | no difference shown |

"No difference shown" is not proof of equality: the interval says how large a loss is still possible.

## 4. Real low-bit checkpoints in vLLM

GPU: NVIDIA L4. Marlin is vLLM's normal kernel for INT4 weights; for FP8 it means the GPU has no native support.

| checkpoint | weights (GB) | test exact (95% CI) | unseen functions | dev exact | BFCL exact (95% CI) | simulated | top-1 vs HF BF16 | KV capacity (tokens) | kernels |
|---|---|---|---|---|---|---|---|---|---|
| ft_bf16 | 3.44 | 86.4% (84.8-87.8) | 85.3% | 84.2% | 89.3% (87.2-91.1) | - | 98.5% | 122368 | none |
| fp8_ct | 2.03 | 85.2% (83.6-86.7) | 83.7% | 84.8% | 89.5% (87.4-91.3) | - | 94.7% | 133632 | none |
| int4_awq | 1.35 | 83.9% (82.2-85.4) | 83.1% | 84.0% | 86.9% (84.7-88.9) | - | 83.4% | 140288 | marlin_fallback |
| int4_gptq | 1.35 | 85.3% (83.7-86.8) | 83.9% | 84.2% | 89.1% (87.0-90.9) | - | 82.4% | 140288 | marlin_fallback |

Change in exact calls compared with BF16 in vLLM, on the same 2000 test examples (McNemar's exact test; p-values Holm-adjusted for the number of rows):

| config | change | 95% interval | calls broken | calls fixed | adjusted p | conclusion |
|---|---|---|---|---|---|---|
| fp8_ct | -1.1 pts | -1.7 to -0.5 | 29 | 7 | 0.001 | worse |
| int4_awq | -2.5 pts | -3.4 to -1.5 | 70 | 21 | 0.000 | worse |
| int4_gptq | -1.1 pts | -1.8 to -0.3 | 38 | 17 | 0.006 | worse |

"No difference shown" is not proof of equality: the interval says how large a loss is still possible.

### Second test: BFCL

BFCL v3 single-turn Python questions, scored with our implementation of its rules and our own prompt. Not an official leaderboard score.

| checkpoint | multiple | parallel | parallel multiple | simple |
|---|---|---|---|---|
| ft_bf16 | 91.5% | 86.0% | 86.0% | 91.5% |
| fp8_ct | 90.5% | 88.0% | 85.0% | 92.0% |
| int4_awq | 88.5% | 83.5% | 80.5% | 91.0% |
| int4_gptq | 90.5% | 87.0% | 83.0% | 92.5% |

Change in exact calls compared with BF16 in vLLM, on the same 1000 BFCL questions (McNemar's exact test; p-values Holm-adjusted for the number of rows):

| config | change | 95% interval | calls broken | calls fixed | adjusted p | conclusion |
|---|---|---|---|---|---|---|
| fp8_ct | +0.2 pts | -0.6 to +1.0 | 6 | 8 | 1.000 | no difference shown |
| int4_awq | -2.4 pts | -3.9 to -0.9 | 40 | 16 | 0.006 | worse |
| int4_gptq | -0.2 pts | -1.2 to +0.8 | 14 | 12 | 1.000 | no difference shown |

"No difference shown" is not proof of equality: the interval says how large a loss is still possible.

### INT4: does the method matter?

Same 4-bit format, tool, calibration data and engine. Only the method differs.

Change in exact calls compared with AWQ, on the same 2000 test examples (McNemar's exact test; p-values Holm-adjusted for the number of rows):

| config | change | 95% interval | calls broken | calls fixed | adjusted p | conclusion |
|---|---|---|---|---|---|---|
| GPTQ | +1.4 pts | +0.4 to +2.4 | 40 | 68 | 0.009 | better |

"No difference shown" is not proof of equality: the interval says how large a loss is still possible.

Change in exact calls compared with AWQ, on the same 1000 BFCL questions (McNemar's exact test; p-values Holm-adjusted for the number of rows):

| config | change | 95% interval | calls broken | calls fixed | adjusted p | conclusion |
|---|---|---|---|---|---|---|
| GPTQ | +2.2 pts | +0.7 to +3.7 | 19 | 41 | 0.006 | better |

"No difference shown" is not proof of equality: the interval says how large a loss is still possible.

On dev: AWQ 84.0%, GPTQ 84.2%. Choice for deployment: **GPTQ**.

## 5. KV-cache quantization on long agent traces

Checkpoint: `/content/drive/MyDrive/qg_full/ckpt/ft_bf16`. Recall = the final call uses the right tracking number. The traces are synthetic order lookups. FP8 / NVFP4 caches use no calibrated scales.

| KV dtype | capacity (tokens) | overall | 4000 tok | 12000 tok | 28000 tok |
|---|---|---|---|---|---|
| auto | 131584 | 93.3% (86.2-96.9) | 100.0% | 96.7% | 83.3% |
| fp8 | 248832 | 92.2% (84.8-96.2) | 100.0% | 96.7% | 80.0% |

![kv recall](kv_recall.png)

## 6. Serving under load

Every checkpoint produces the same number of tokens per request and no prompt can come from a prefix cache. Cost assumes the GPU is kept busy at that concurrency. p99 is shown only for 200 or more requests.

**local_fp8_ct_kv-auto** - `qg-fp8_ct-715917c5` at http://127.0.0.1:8011/v1 (no GPU price given, NVIDIA L4)

| concurrency | requests | tokens each | out tok/s | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 | TPOT p95 | e2e p95 | errors | $/1M out tok | $/1k requests |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 64 | 64 | 95.3 | 0.025s | 0.042s | - | 10.2ms | 10.4ms | 0.699s | 0 | - | - |
| 4 | 64 | 64 | 332.2 | 0.055s | 0.091s | - | 11.2ms | 12.0ms | 0.814s | 0 | - | - |
| 16 | 128 | 64 | 901.0 | 0.174s | 0.287s | - | 14.9ms | 17.4ms | 1.189s | 0 | - | - |
| 32 | 256 | 64 | 1214.2 | 0.252s | 0.457s | 0.615 | 22.6ms | 25.1ms | 1.805s | 0 | - | - |
| 64 | 512 | 64 | 1513.7 | 0.323s | 0.823s | 1.310 | 36.9ms | 40.0ms | 3.132s | 0 | - | - |

**local_ft_bf16_kv-auto** - `qg-ft_bf16-39e4fb3b` at http://127.0.0.1:8011/v1 (no GPU price given, NVIDIA L4)

| concurrency | requests | tokens each | out tok/s | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 | TPOT p95 | e2e p95 | errors | $/1M out tok | $/1k requests |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 64 | 64 | 61.8 | 0.031s | 0.054s | - | 14.8ms | 15.0ms | 1.002s | 0 | - | - |
| 4 | 64 | 64 | 227.3 | 0.095s | 0.148s | - | 16.1ms | 17.5ms | 1.186s | 0 | - | - |
| 16 | 128 | 64 | 656.5 | 0.254s | 0.408s | - | 20.5ms | 23.6ms | 1.666s | 0 | - | - |
| 32 | 256 | 64 | 936.5 | 0.346s | 0.587s | 0.832 | 28.9ms | 32.4ms | 2.374s | 0 | - | - |
| 64 | 512 | 64 | 1121.2 | 0.446s | 1.685s | 3.298 | 46.2ms | 59.1ms | 4.379s | 0 | - | - |

**local_int4_awq_kv-auto** - `qg-int4_awq-afa5e4ec` at http://127.0.0.1:8011/v1 (no GPU price given, NVIDIA L4)

| concurrency | requests | tokens each | out tok/s | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 | TPOT p95 | e2e p95 | errors | $/1M out tok | $/1k requests |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 64 | 64 | 138.0 | 0.028s | 0.048s | - | 6.8ms | 7.1ms | 0.493s | 0 | - | - |
| 4 | 64 | 64 | 445.8 | 0.078s | 0.128s | - | 7.7ms | 8.7ms | 0.632s | 0 | - | - |
| 16 | 128 | 64 | 1024.5 | 0.173s | 0.364s | - | 12.8ms | 15.2ms | 1.085s | 0 | - | - |
| 32 | 256 | 64 | 1283.6 | 0.316s | 0.624s | 0.772 | 20.0ms | 23.4ms | 1.766s | 0 | - | - |
| 64 | 512 | 64 | 1445.4 | 0.402s | 1.015s | 1.490 | 38.1ms | 41.7ms | 3.441s | 0 | - | - |

**local_int4_gptq_kv-auto** - `qg-int4_gptq-affde6ff` at http://127.0.0.1:8011/v1 (no GPU price given, NVIDIA L4)

| concurrency | requests | tokens each | out tok/s | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 | TPOT p95 | e2e p95 | errors | $/1M out tok | $/1k requests |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 64 | 64 | 138.0 | 0.028s | 0.048s | - | 6.8ms | 7.1ms | 0.494s | 0 | - | - |
| 4 | 64 | 64 | 445.7 | 0.075s | 0.129s | - | 7.7ms | 8.8ms | 0.641s | 0 | - | - |
| 16 | 128 | 64 | 1018.0 | 0.219s | 0.363s | - | 12.4ms | 15.3ms | 1.080s | 0 | - | - |
| 32 | 256 | 64 | 1282.8 | 0.317s | 0.555s | 0.770 | 19.9ms | 23.4ms | 1.759s | 0 | - | - |
| 64 | 512 | 64 | 1416.4 | 0.408s | 1.356s | 1.621 | 37.5ms | 43.4ms | 3.274s | 0 | - | - |

![output_tok_per_s](throughput.png)

![ttft_p95](ttft_p95.png)

## 7. Endpoint checks (chat template / bring-up)

| endpoint | exact (our template) | exact (server chat template) | identical outputs | errors |
|---|---|---|---|---|
| local_fp8_ct_kv-auto | 86.0% | 85.7% | 97.3% | 0 |
| local_ft_bf16_kv-auto | 86.4% | 86.4% | 99.4% | 0 |
| local_int4_awq_kv-auto | 83.9% | 83.9% | 99.0% | 0 |
| local_int4_gptq_kv-auto | 85.4% | 85.4% | 99.2% | 0 |

## What these results do not show

- One model, one fine-tune, one random seed, one skill (two test sets). Differences between seeds are not measured.
- The base model may have seen public xLAM data before; that would affect all configs equally.
- "Unseen" means an unseen function name. A similar function under another name may be in training data.
- Exact match is strict: a call that spells out a default argument counts as wrong.
- Functions are never executed. Only the generated call is checked.
- Speed through Parasail includes the network, so compare those runs only with each other.
