# Runbook: the next customer checkpoint

When a new fine-tuned checkpoint arrives, run this list. Each step names the command and what "good" looks like.

| # | Step | Command | Pass when |
|---|---|---|---|
| 1 | Point the config at the new checkpoint | copy `configs/default.yaml`, set `model.base_id` (and skip `finetune`: copy the weights to `<run_dir>/ckpt/ft_bf16`) | `prepare` builds the splits |
| 2 | Write the skill test | replace the xLAM loader in `data.py` with the customer's prompts and expected outputs | BF16 scores what the customer expects |
| 3 | Bring-up in vLLM | `realcheck --checkpoints ft_bf16` | top-1 agreement with HF ≥ 99%, same exact-call accuracy |
| 4 | Chat template check | `bench --ckpt ft_bf16 --with-eval` | 0 errors and "identical outputs" ≥ 90% between our template and the server's |
| 5 | Quantize | `calib`, then `scripts/quantize_llmcompressor.py fp8 / awq / gptq`, then `realcheck` | on **dev**, pick the cheapest format whose drop is within the customer's budget; confirm once on test, and check the interval, not only the average |
| 6 | Repair if needed | `repair --sources domain mined` | dev accuracy back within budget, general KL not worse |
| 7 | Real kernels | `realcheck` | same accuracy again on the target GPU; FP8 without a Marlin fallback |
| 8 | KV cache | `kvcache` | recall at the customer's context length matches BF16 KV |
| 9 | Load test with their traffic shape | `bench` (set `bench.max_tokens`, concurrency levels to match their traffic) | p95/p99 TTFT and TPOT within their SLO at their peak concurrency |
| 10 | Cost | read $/1M tokens in the report | below the customer's target |
| 11 | Hosted dry run | `parasail run ... --dry-run`, then `parasail run ...` | same accuracy on the hosted GPU; "OFFLINE: billing stopped" is printed |
| 12 | Log it | add anything that broke to `FAILURES.md` | the next run is faster |
