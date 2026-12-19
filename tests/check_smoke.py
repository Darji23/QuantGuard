"""Checks the VALUES the smoke test produced, not just that files exist."""
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
R = {p.stem: json.loads(p.read_text()) for p in (run / "results").glob("*.json")}


def need(ok, what):
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        sys.exit(1)


need(R["ptq_bf16"]["general"]["kl"] < 1e-9, "BF16 compared with itself has zero KL")
need(R["ptq_fp8"]["general"]["kl"] > 0 and "export_dir" in R["ptq_fp8"], "fp8 was quantized, measured and exported")
need(all(f"qad_fp8_{s}" in R for s in ("generic", "domain", "mined", "parasail")), "every repair source ran")
need({"real_ft_bf16", "real_fp8"} <= set(R) and "error" not in R["real_fp8"], "real-kernel stage ran")
need(R["real_ft_bf16"]["general"]["top1_agree_vs_hf_bf16"] == 1.0, "HF vs vLLM agreement is 100% for a faithful engine")
need("error" in R["kvcache"]["dtypes"]["nvfp4"] and "accuracy" in R["kvcache"]["dtypes"]["fp8"],
     "an unsupported KV dtype is recorded without stopping the others")
names = ("ft_bf16", "fp8_ct", "int4_awq", "int4_gptq", "base")
need(all("bfcl" in R[f"real_{n}"] and "dev_toolcall" in R[f"real_{n}"] for n in names), "base, BF16, FP8 and both INT4 "
     "checkpoints answered test, dev and BFCL")
meta = json.loads((run / "data" / "splits_meta.json").read_text())["info"]
need(meta["sizes"]["bfcl"] == 6 and meta["sizes"]["train"] > 48, "n_train: all uses everything that is left")
b = R["bench_local_fp8_ct_kv-auto"]
need([r["requests"] for r in b["sweep"]] == [8, 32] and not any(r["errors"] for r in b["sweep"]), "local load test")
p = R["parasail_fp8_h100"]
need(p["stop_confirmed"] is True and "error" not in p, "deployment was confirmed stopped")
need(p["bench"]["sweep"] and p["endpoint_eval"]["errors"] == 0, "deployment was tested")
need([r["prompts_at_once"] for r in p["bench"]["batched"]] == [8, 16]
     and not any(r["errors"] for r in p["bench"]["batched"]), "batched load test")
L = json.loads((run / "parasail_ledger.json").read_text())
need([e["state"] for e in L["entries"]].count("closed") == len(L["entries"]) == 2, "ledger has both costs, none open")
text = "".join(f.read_text() for f in (run / "results").glob("*.json"))
need("test-key" not in text and "read-only-token" not in text, "no secrets in the results")
rep = (run / "report" / "REPORT.md").read_text()
need("Plumbing test only" in rep and "adjusted p" in rep and "leakage controls" in rep
     and "Second test: BFCL" in rep and "does the method matter" in rep, "report is complete")
need("Ignored results" not in rep, "no stale results in the report")
