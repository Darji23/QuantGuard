"""Stage 7: collect every result JSON into report/REPORT.md plus three charts."""
import json

from quantguard.data import LABELS
from quantguard.scoring import holm, paired, wilson

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _f(x, d=3):
    return "-" if x is None else (f"{x:.{d}f}" if isinstance(x, (int, float)) else str(x))


def _pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def _ci(p, n):
    lo, hi = wilson(p, n)
    return f"{100 * p:.1f}% ({100 * lo:.1f}-{100 * hi:.1f})"


def _compare(md, rows, base, base_name, field="toolcall", what="test examples"):
    """Paired comparison of every config with the same baseline on the same test examples."""
    rows = [(label, v) for label, v in rows if field in v and len(v[field]["exact_vec"]) == len(base["exact_vec"])]
    if not rows:
        return
    tests = [paired(base["exact_vec"], v[field]["exact_vec"]) for _, v in rows]
    adj = holm([t["p"] for t in tests])
    md += [f"Change in exact calls compared with {base_name}, on the same {tests[0]['n']} {what} "
           "(McNemar's exact test; p-values Holm-adjusted for the number of rows):", "",
           "| config | change | 95% interval | calls broken | calls fixed | adjusted p | conclusion |",
           "|---|---|---|---|---|---|---|"]
    for (label, _), t, p in zip(rows, tests, adj):
        verdict = ("worse" if t["diff"] < 0 else "better") if p < 0.05 else "no difference shown"
        md.append(f"| {label} | {100 * t['diff']:+.1f} pts | {100 * t['ci'][0]:+.1f} to {100 * t['ci'][1]:+.1f} | "
                  f"{t['lost']} | {t['won']} | {p:.3f} | {verdict} |")
    md += ["", "\"No difference shown\" is not proof of equality: the interval says how large a loss is still possible.", ""]


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _load_all(cfg):
    """Results of the current checkpoint and splits only. Returns (results, names of ignored files)."""
    from quantguard.common import get_splits, run_key, source_ckpt
    get_splits(cfg)
    key = run_key(cfg, source_ckpt(cfg))
    out, stale = {}, []
    for p in sorted((cfg.root / "results").glob("*.json")):
        r = json.loads(p.read_text())
        keyed = not p.stem.startswith(("parasail_", "push_"))
        if keyed and r.get("key") != key:
            stale.append(p.stem)
            continue
        if p.stem.startswith("parasail_"):                  # the bill stays, whatever happened to the checkpoint
            r = {k: v for k, v in r.items() if k not in ("bench", "endpoint_eval")}
        out[p.stem] = r
    return out, stale


def run(cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from quantguard.common import splits_meta
    R, stale = _load_all(cfg)
    info = splits_meta(cfg)["info"]
    rep = cfg.root / "report"
    rep.mkdir(exist_ok=True)
    md = ["# QuantGuard report", "",
          f"Base model: `{cfg['model']['base_id']}` | data: `{cfg['data']['source']}` | run dir: `{cfg['run_dir']}`", ""]
    if cfg["data"]["source"] == "synthetic":
        md += ["> **Plumbing test only.** Synthetic data: the quality numbers below mean nothing.", ""]
    if cfg["eval"]["limit"]:
        md += [f"> **Quick look.** Only the first {cfg['eval']['limit']} test examples were used.", ""]
    if stale:
        md += ["> Ignored results from another checkpoint, split or setting: " + ", ".join(f"`{x}`" for x in stale), ""]
    md += ["## Data and leakage controls", "",
           f"- Split sizes: {info['sizes']}, from {info['raw_rows']} rows with {info['unique_queries']} unique queries.",
           f"- Not used: {info['raw_rows'] - info['unique_queries']} repeats, {info['near_duplicates_dropped']} near-duplicates "
           f"of evaluation queries, {info['too_long']} too long, and the {info['held_out_rows']} rows that touch a held-out "
           "function (some of these form the unseen half of test).",
           f"- BFCL is an independent second test. {info['bfcl_functions_also_in_train']} of its function names also occur in "
           "the training data; its queries do not.",
           f"- Repeated queries are used once (case, punctuation and numbers ignored). {info['near_duplicates_dropped']} "
           "near-duplicates of dev / test queries were kept out of the other splits.",
           f"- {info['held_out_functions']} functions are held out: they appear only in the \"unseen functions\" part of "
           "test, never in training, calibration or repair data.",
           "- Calibration and repair use the BF16 model's own answers; gold answers of those splits are deleted.",
           "- Choices are made on dev. Test is only reported.", ""]

    # 1. Fine-tune ---------------------------------------------------------------------------------
    ft = dict(R.get("finetune") or {})
    for k, name in (("base", "real_base"), ("ft", "real_ft_bf16")):
        if "toolcall" in R.get(name, {}):
            ft[k] = R[name]                      # scored in vLLM, all test sets
    if "base" in ft or "ft" in ft:
        md += ["## 1. The customer checkpoint (LoRA fine-tune for tool calling)", "",
               "| model | valid JSON | right function | exact call (95% CI) | exact, seen functions | exact, unseen functions | "
               "BFCL exact (95% CI) |", "|---|---|---|---|---|---|---|"]
        for k in ("base", "ft"):
            if k in ft:
                t = ft[k]["toolcall"]
                md.append(f"| {'base' if k == 'base' else 'fine-tuned'} | {_pct(t['valid_json'])} | "
                          f"{_pct(t['name_acc'])} | {_ci(t['exact_acc'], t['n'])} | " +
                          " | ".join(_pct(t["slices"].get(x, {}).get("exact_acc"))
                                     for x in ("seen functions", "unseen functions")) +
                          f" | {_ci(ft[k]['bfcl']['exact_acc'], ft[k]['bfcl']['n']) if 'bfcl' in ft[k] else '-'} |")
        md.append("")
        if "base" in ft and "ft" in ft:
            _compare(md, [("fine-tuned", ft["ft"])], ft["base"]["toolcall"], "the base model")
            if "bfcl" in ft["base"]:
                _compare(md, [("fine-tuned", ft["ft"])], ft["base"]["bfcl"], "the base model", "bfcl", "BFCL questions")

    # 2. PTQ + 3. QAD (simulated) -----------------------------------------------------------------
    rows = [(k, v) for k, v in R.items() if k.startswith("ptq_") and "toolcall" in v] + \
           [(k, v) for k, v in R.items() if k.startswith("qad_") and "toolcall" in v]
    if rows:
        md += ["## 2. Skill vs general quality after quantization (simulated, ModelOpt)", "",
               "General KL and top-1 are measured against the BF16 fine-tuned model on WikiText. "
               "Answer KL is on the gold tool-call tokens.", "",
               "| config | exact call (95% CI) | unseen functions | dev exact | valid JSON | answer KL | general KL | "
               "general top-1 | ppl |", "|---|---|---|---|---|---|---|---|---|"]
        for k, v in rows:
            t, g, a = v["toolcall"], v.get("general", {}), v.get("token_roles", {}).get("all", {})
            md.append(f"| {v.get('label', k)} | {_ci(t['exact_acc'], t['n'])} | "
                      f"{_pct(t['slices'].get('unseen functions', {}).get('exact_acc'))} | "
                      f"{_pct(v.get('dev_toolcall', {}).get('exact_acc'))} | {_pct(t['valid_json'])} | {_f(a.get('kl'), 4)} | "
                      f"{_f(g.get('kl'), 4)} | {_pct(g.get('top1_agree'))} | {_f(g.get('ppl'), 2)} |")
        md.append("")
        base = R.get("ptq_bf16", {}).get("toolcall")
        if base:
            _compare(md, [(v.get("label", k), v) for k, v in rows if k != "ptq_bf16"], base, "BF16")
        bad = [(k, v["export_error"]) for k, v in rows if v.get("export_error")]
        md += [f"- export of `{k}` failed: {e}" for k, e in bad] + ([""] if bad else [])

        roles = [lab for lab in LABELS]
        md += ["### Which answer tokens break first (KL by token role)", "",
               "| config | " + " | ".join(roles) + " |", "|---|" + "---|" * len(roles)]
        for k, v in rows:
            tr = v.get("token_roles")
            if tr and k != "ptq_bf16":
                md.append(f"| {v.get('label', k)} | " + " | ".join(_f(tr.get(r, {}).get("kl"), 4) for r in roles) + " |")
        md.append("")
        plot_rows = [(k, v) for k, v in rows if k != "ptq_bf16" and v.get("token_roles")][:8]
        if plot_rows:
            fig, ax = plt.subplots(figsize=(9.5, 3.6))
            present = [r for r in roles if any(r in v["token_roles"] for _, v in plot_rows)]
            w = 0.8 / len(plot_rows)
            for i, (k, v) in enumerate(plot_rows):
                xs = [j + i * w - 0.4 + w / 2 for j in range(len(present))]
                ys = [v["token_roles"].get(r, {}).get("kl", 0) for r in present]
                ax.bar(xs, ys, width=w * 0.9, color=SERIES[i], label=v.get("label", k), edgecolor="white", linewidth=1)
            ax.set_xticks(range(len(present)))
            ax.set_xticklabels(present)
            _style(ax, "KL vs BF16 on tool-call answer tokens, by token role", "token role", "KL (nats/token)")
            ax.legend(frameon=False, fontsize=8, labelcolor=TEXT2, loc="upper left", bbox_to_anchor=(1.0, 1.0))
            fig.tight_layout()
            fig.savefig(rep / "token_roles.png", dpi=160)
            plt.close(fig)
            md += ["![token roles](token_roles.png)", ""]

    # QAD sources -----------------------------------------------------------------------------------
    qad = [(k, v) for k, v in R.items() if k.startswith("qad_") and "toolcall" in v]
    if qad:
        md += ["## 3. Repair with QAD: which unlabeled data recovers the skill?", "",
               "| source | unique sequences | too long, skipped | disagreement mined | train tokens | dev exact | test exact (95% CI) | "
               "general KL |", "|---|---|---|---|---|---|---|---|"]
        for k, v in qad:
            info, tr = v.get("source_info", {}), v.get("train", {})
            md.append(f"| {v['source']} | {info.get('unique_sequences')} | {info.get('skipped_too_long', 0)} | {_pct(info.get('disagreement_rate'))} | "
                      f"{tr.get('train_tokens')} | {_pct(v['dev_toolcall']['exact_acc'])} | "
                      f"{_ci(v['toolcall']['exact_acc'], v['toolcall']['n'])} | {_f(v.get('general', {}).get('kl'), 4)} |")
        best = max(qad, key=lambda kv: kv[1]["dev_toolcall"]["exact_acc"])[1]
        md += ["", f"Selected on dev: **{best['source']}**. Same number of steps for every source, one random seed.", ""]
        before = R.get(f"ptq_{best['format']}", {}).get("toolcall")
        if before:
            _compare(md, [(v["label"], v) for _, v in qad], before, f"{best['format']} without repair")

    # 4. Real kernels --------------------------------------------------------------------------------
    order = ["real_ft_bf16", "real_fp8", "real_fp8_ct", "real_int4_awq", "real_int4_gptq"]
    real = sorted([(k, v) for k, v in R.items() if k.startswith("real_") and k != "real_base"],
                  key=lambda kv: (order.index(kv[0]) if kv[0] in order else 99, kv[0]))
    if real:
        gpus = sorted({str(v.get("gpu")) for _, v in real})
        md += ["## 4. Real low-bit checkpoints in vLLM", "", f"GPU: {', '.join(gpus)}. Marlin is vLLM's normal kernel for INT4 "
               "weights; for FP8 it means the GPU has no native support.", "",
               "| checkpoint | weights (GB) | test exact (95% CI) | unseen functions | dev exact | BFCL exact (95% CI) | "
               "simulated | top-1 vs HF BF16 | KV capacity (tokens) | kernels |", "|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in real:
            if "error" in v:
                md.append(f"| {v['checkpoint']} | load failed: {v['error']} | | | | | | | | |")
                continue
            sim = v.get("simulated_toolcall", {}).get("exact_acc")
            fb = ", ".join(n for n, on in v.get("kernels", {}).items() if on) or "none"
            t, b = v["toolcall"], v.get("bfcl")
            md.append(f"| {v['checkpoint']} | {_f(v.get('weights_gb'), 2)} | {_ci(t['exact_acc'], t['n'])} | "
                      f"{_pct(t['slices'].get('unseen functions', {}).get('exact_acc'))} | "
                      f"{_pct(v['dev_toolcall']['exact_acc'])} | {_ci(b['exact_acc'], b['n']) if b else '-'} | {_pct(sim)} | "
                      f"{_pct(v['general']['top1_agree_vs_hf_bf16'])} | {v.get('kv_cache_tokens')} | {fb} |")
        md.append("")
        rb, rest = R.get("real_ft_bf16", {}), [(v["checkpoint"], v) for k, v in real if k != "real_ft_bf16"]
        if "toolcall" in rb:
            _compare(md, rest, rb["toolcall"], "BF16 in vLLM")
        if "bfcl" in rb:
            md += ["### Second test: BFCL", "", "BFCL v3 single-turn Python questions, scored with our implementation of its "
                   "rules and our own prompt. Not an official leaderboard score.", ""]
            cats = sorted(rb["bfcl"]["slices"])
            md += ["| checkpoint | " + " | ".join(cats) + " |", "|---|" + "---|" * len(cats)]
            for _, v in real:
                if "bfcl" in v:
                    md.append(f"| {v['checkpoint']} | " + " | ".join(_pct(v["bfcl"]["slices"][c]["exact_acc"]) for c in cats) + " |")
            md.append("")
            _compare(md, rest, rb["bfcl"], "BF16 in vLLM", "bfcl", "BFCL questions")
        awq, gptq = R.get("real_int4_awq", {}), R.get("real_int4_gptq", {})
        if "toolcall" in awq and "toolcall" in gptq:
            md += ["### INT4: does the method matter?", "", "Same 4-bit format, tool, calibration data and engine. Only the "
                   "method differs.", ""]
            _compare(md, [("GPTQ", gptq)], awq["toolcall"], "AWQ")
            if "bfcl" in awq:
                _compare(md, [("GPTQ", gptq)], awq["bfcl"], "AWQ", "bfcl", "BFCL questions")
            a, g = awq["dev_toolcall"]["exact_acc"], gptq["dev_toolcall"]["exact_acc"]
            md += [f"On dev: AWQ {_pct(a)}, GPTQ {_pct(g)}. Choice for deployment: "
                   f"**{'a tie, so either' if a == g else 'AWQ' if a > g else 'GPTQ'}**.", ""]

    # 5. KV cache -------------------------------------------------------------------------------------
    kv = R.get("kvcache")
    if kv:
        md += ["## 5. KV-cache quantization on long agent traces", "",
               f"Checkpoint: `{kv['checkpoint']}`. Recall = the final call uses the right tracking number. "
               "The traces are synthetic order lookups. FP8 / NVFP4 caches use no calibrated scales.", ""]
        lens = sorted({int(L) for d in kv["dtypes"].values() if "by_length" in d for L in d["by_length"]})
        md += ["| KV dtype | capacity (tokens) | overall | " + " | ".join(f"{L} tok" for L in lens) + " |",
               "|---|---|---|" + "---|" * len(lens)]
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        for i, (dt, d) in enumerate(kv["dtypes"].items()):
            if "error" in d:
                md.append("| " + " | ".join([dt, f"failed to load ({d['error']})", "-"] + ["-"] * len(lens)) + " |")
                continue
            accs = [d["by_length"].get(str(L), {}).get("accuracy") for L in lens]
            md.append(f"| {dt} | {d.get('kv_cache_tokens')} | {_ci(d['accuracy'], len(d['correct_vec']))} | " +
                      " | ".join(_pct(a) for a in accs) + " |")
            ax.plot(lens, [a if a is not None else float("nan") for a in accs], marker="o", markersize=5,
                    linewidth=2, color=SERIES[i], label=f"KV {dt}")
        _style(ax, "Recall of an early tool result vs trace length", "trace length (tokens)", "recall")
        ax.set_ylim(0, 1.05)
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT2)
        fig.tight_layout()
        fig.savefig(rep / "kv_recall.png", dpi=160)
        plt.close(fig)
        md += ["", "![kv recall](kv_recall.png)", ""]

    # 6. Serving ---------------------------------------------------------------------------------------
    bench = [(k, v) for k, v in R.items() if k.startswith("bench_")]
    if bench:
        md += ["## 6. Serving under load", "",
               "Every checkpoint produces the same number of tokens per request and no prompt can come from a prefix cache. "
               "Cost assumes the GPU is kept busy at that concurrency. p99 is shown only for 200 or more requests. "
               "Where a row has errors, the server refused some requests: its speed is not comparable and not plotted.", ""]
        for k, v in bench:
            md += [f"**{v['label']}** - `{v['model']}` at {v['endpoint']} ("
                   + (f"GPU price ${v['gpu_price_per_hour']}/h" if v.get("gpu_price_per_hour") else "no GPU price given")
                   + (f", {v['gpu']}" if v.get("gpu") else "") + ")",
                   "", "| concurrency | requests | tokens each | out tok/s | TTFT p50 | TTFT p95 | TTFT p99 | TPOT p50 | TPOT p95 | "
                   "e2e p95 | errors | $/1M out tok | $/1k requests |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in v["sweep"]:
                p99 = r["ttft_p99"] if r["requests"] >= 200 else None
                md.append(f"| {r['concurrency']} | {r['requests']} | {_f(r['mean_out_tokens'], 0)} | "
                          f"{_f(r['output_tok_per_s'], 1)} | {_f(r['ttft_p50'])}s | {_f(r['ttft_p95'])}s | {_f(p99)} | "
                          f"{_f(1000 * (r['tpot_p50'] or 0), 1)}ms | {_f(1000 * (r['tpot_p95'] or 0), 1)}ms | "
                          f"{_f(r['e2e_p95'])}s | {r['errors']} | {_f(r.get('usd_per_1m_output_tokens'), 2)} | "
                          f"{_f(r.get('usd_per_1k_requests'), 4)} |")
            md.append("")
            if v.get("batched"):
                md += ["Batched: few requests that carry several prompts each. This is the throughput of the GPU with that many "
                       "prompts at once, not the experience of that many users.", "",
                       "| prompts at once | requests x prompts | prompts | out tok/s | request p50 | request p95 | errors | "
                       "$/1M out tok |", "|---|---|---|---|---|---|---|---|"]
                for r in v["batched"]:
                    md.append(f"| {r['prompts_at_once']} | {r['requests_at_once']} x {r['prompts_per_request']} | {r['prompts']} | "
                              f"{_f(r['output_tok_per_s'], 1)} | {_f(r['request_p50'])}s | {_f(r['request_p95'])}s | {r['errors']} | "
                              f"{_f(r.get('usd_per_1m_output_tokens'), 2)} |")
                md.append("")
        for metric, title, ylabel, fname in [("output_tok_per_s", "Throughput vs concurrency", "output tokens/s",
                                              "throughput.png"),
                                             ("ttft_p95", "p95 time to first token vs concurrency", "seconds",
                                              "ttft_p95.png")]:
            fig, ax = plt.subplots(figsize=(6.5, 3.4))
            for i, (k, v) in enumerate(bench[:8]):
                xs = [r["concurrency"] for r in v["sweep"]]
                ax.plot(xs, [float("nan") if r["errors"] else r[metric] or float("nan") for r in v["sweep"]], marker="o", markersize=5, linewidth=2,
                        color=SERIES[i], label=v["label"])
            ax.set_xscale("log", base=2)
            ticks = sorted({r["concurrency"] for _, v in bench[:8] for r in v["sweep"]})
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(t) for t in ticks])
            ax.minorticks_off()
            _style(ax, title, "concurrent requests", ylabel)
            if len(bench) > 1:
                ax.legend(frameon=False, fontsize=8, labelcolor=TEXT2)
            fig.tight_layout()
            fig.savefig(rep / fname, dpi=160)
            plt.close(fig)
            md += [f"![{metric}]({fname})", ""]

    # 7. Endpoint checks and Parasail -----------------------------------------------------------------
    eps = [(k, v) for k, v in R.items() if k.startswith("endpoint_")]
    if eps:
        md += ["## 7. Endpoint checks (chat template / bring-up)", "",
               "| endpoint | exact (our template) | exact (server chat template) | identical outputs | errors |",
               "|---|---|---|---|---|"]
        for k, v in eps:
            md.append(f"| {v['label']} | {_pct(v['completions_mode']['exact_acc'])} | {_pct(v['chat_mode']['exact_acc'])} | "
                      f"{_pct(v['same_output_rate'])} | {v['errors']} |")
        md.append("")
    ps = [(k, v) for k, v in R.items() if k.startswith("parasail_") and "price_per_hour" in v]
    if ps:
        md += ["## 8. Parasail dedicated deployments", "", "| run | device | online after | create to stop | cost if billed by minute | cost if billed by started hour | "
               "stop confirmed | error |", "|---|---|---|---|---|---|---|---|"]
        for k, v in ps:
            dev = v.get("device", {})
            md.append(f"| {v['label']} | {dev.get('displayName') or dev.get('device')} | {_f(v.get('online_after_s'), 0)}s | "
                      f"{_f(v.get('minutes_from_create_to_stop'), 1)} min | ${_f(v.get('cost_if_billed_by_minute'), 2)} | "
                      f"${_f(v.get('cost_worst_case'), 2)} | {v.get('stop_confirmed')} | {v.get('error', '-')} |")
        md += ["", "The billing granularity is not documented; compare with the Parasail invoice.", ""]
    g = R.get("parasail_gen_prompts")
    if g:
        md += [f"Generated {g['n']} unlabeled domain prompts with `{g['model']}` for about ${g['approx_cost_usd']:.4f}.", ""]

    errs = [(k, v) for k, v in R.items() if k.endswith("_error")]
    if errs:
        md += ["## Stages that failed", ""] + [f"- `{k}`: {v.get('error')}" for k, v in errs] + [""]
    md += ["## What these results do not show", "",
           "- One model, one fine-tune, one random seed, one skill (two test sets). Differences between seeds are not measured.",
           "- The base model may have seen public xLAM data before; that would affect all configs equally.",
           "- \"Unseen\" means an unseen function name. A similar function under another name may be in training data.",
           "- Exact match is strict: a call that spells out a default argument counts as wrong.",
           "- Functions are never executed. Only the generated call is checked.",
           "- Speed through Parasail includes the network, so compare those runs only with each other.", ""]
    (rep / "REPORT.md").write_text("\n".join(md))
    print(f"[report] {rep / 'REPORT.md'}")
    return rep / "REPORT.md"
