# What broke, and how I found it

Fill this in while you run the pipeline. Interviewers for inference roles ask exactly this:
*what did you run, what broke, and how did you figure it out?*

| Date | Stage | Symptom | How I found the cause | Root cause | Fix | Time lost |
|---|---|---|---|---|---|---|
| | | | | | | |

## Things worth watching for
- A checkpoint that **loads** in vLLM but gives worse answers than in HF (compare `realcheck` top-1 agreement).
- Chat-mode answers that differ from completions-mode answers (`--with-eval`): template or thinking-flag mismatch.
- Kernel log lines mentioning **Marlin** or **emulation**: the format is not running natively on that GPU.
- vLLM rejecting a `kv_cache_dtype` on a given GPU / version.
- Parasail `support` returning `supported: false`, or a deployment stuck in STARTING / going to ERROR.
- Latency fine at concurrency 1 but p99 jumping at 32+: batching limits, KV-cache capacity, connection limits.
- Out-of-memory during QAD (lower `repair.batch_size` or `repair.seq_len`).
