"""Generates notebooks/QuantGuard_Colab.ipynb (run from the project root)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# QuantGuard on Colab

**Does quantization break what the customer fine-tuned, and what does it save?** BF16 against FP8, INT4-AWQ and INT4-GPTQ.

| Sections | Runtime | Time |
|---|---|---|
| 0 | every session | a few minutes |
| 1 to 6 | **L4**, the same kind of GPU for all of them | about 2 h training, the rest about 2 h |
| 7 and 8 (Parasail, report) | **CPU** is enough | about 30 min |

Run the cells one at a time, never "Run all". Everything is saved on Drive: in a new session, run section 0 again and go on
where you were.

Before you start:
1. Accept the terms of the [xLAM dataset](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) on Hugging Face.
2. In Colab's **Secrets** panel (key icon), add these and allow this notebook to read them. Never paste a key into a cell.

| Secret | What | When |
|---|---|---|
| `HF_TOKEN` | Hugging Face token with **write** access | before you start |
| `PARASAIL_API_KEY` | from the Parasail website | section 7 |
| `HF_READ_TOKEN` | a **separate read-only** Hugging Face token, the one Parasail gets | section 7, after the upload |
""")
md("## 0. Setup")
code("!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv")
md("""
Install **one** of the two, then **restart the session once** (Runtime > Restart session) and go on with the next cell.
The versions are the ones the published results were made with.
""")
code("""
# GPU session (sections 1 to 6)
!pip -q install vllm==0.35.0
!pip -q install "nvidia-modelopt[hf]==0.49.0" peft==0.22.0 datasets==5.0.1 accelerate httpx pyyaml
""")
code("""
# CPU session (sections 7 and 8 only)
!pip -q install transformers==5.23.0 httpx pyyaml matplotlib
""")
md("Get the code from GitHub.")
code("""
!git clone -q https://github.com/Darji23/QuantGuard.git /content/quantguard || git -C /content/quantguard pull
%cd /content/quantguard
!pip list 2>/dev/null | grep -iE "^(vllm|torch|transformers|nvidia-modelopt|peft) "
""")
md("""
Secrets, and where to keep results. Keep them on Drive (about 10 GB; check that much is free): a Colab reset would otherwise wipe the checkpoints
**and the spending record**. Use a new folder for every run with different data settings.
""")
code("""
import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
for k in ("PARASAIL_API_KEY", "HF_READ_TOKEN"):
    try:
        os.environ[k] = userdata.get(k)
    except Exception:
        print(f"No {k} secret yet: section 7 will need it.")
from huggingface_hub import login
login(token=os.environ["HF_TOKEN"])

USE_DRIVE = True
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    os.environ["QG_RUN_DIR"] = "/content/drive/MyDrive/qg_full"
else:
    os.environ["QG_RUN_DIR"] = "/content/qg_full"
print("results go to", os.environ["QG_RUN_DIR"])
""")
md("""
**The path printed above must end with `qg_full` on Drive.** Run this cell again whenever you change a secret.

Tests (a few minutes, no money): the leakage rules, the spending guard, and every stage with a tiny model. Run them in the first
session and whenever the code changed. Don't continue unless you see `SMOKE TEST PASSED`.
""")
code("!pip -q install pytest aiohttp && python -m pytest -q tests/test_logic.py 2>&1 | tail -3\n!bash tests/smoke_test.sh 2>&1 | tail -25")

md("""
## 1. The customer checkpoint
`prepare` downloads xLAM and BFCL and cuts leak-checked splits. `finetune` trains on **every** example that is left, which takes
**hours** on an L4. It saves its state every 200 steps: if Colab disconnects, run section 0 and the same cell again and it
continues. It took about 2 hours. "Memory allocation failed" warnings are harmless while the step number keeps rising.
""")
code("!python -m quantguard prepare")
code("!python -m quantguard finetune")
md("""
Did it work? This scores the model before and after fine-tuning in vLLM, on test, dev and BFCL.
`ft_bf16` should agree with Hugging Face on about 98-99% of top-1 tokens (we got 98.5%). If it is below 98%, stop here.
""")
code("!python -m quantguard realcheck --checkpoints base ft_bf16")

md("""
## 2. Make the FP8, INT4-AWQ and INT4-GPTQ checkpoints
With llm-compressor, in its own environment. AWQ and GPTQ get the same unlabeled calibration data and the same number format.
""")
code("!python -m quantguard calib")
code("""
!pip -q install virtualenv && virtualenv -q /content/llmc
!/content/llmc/bin/pip -q install llmcompressor==0.16.0
!/content/llmc/bin/python scripts/quantize_llmcompressor.py fp8 $QG_RUN_DIR
!/content/llmc/bin/python scripts/quantize_llmcompressor.py awq $QG_RUN_DIR
!/content/llmc/bin/python scripts/quantize_llmcompressor.py gptq $QG_RUN_DIR
""")
md("""
**Are the weights really there?** Once, Drive kept the small files of `fp8_ct` but not its 2 GB of weights. Every line below must
show a size. Then look at the folder in Drive on the web too, before you end the session.
""")
CHECK = """
import os
from pathlib import Path
for d in sorted((Path(os.environ["QG_RUN_DIR"]) / "ckpt").iterdir()):
    gb = sum(f.stat().st_size for f in d.glob("*.safetensors")) / 1e9
    print(f"{d.name:<12} {gb:.2f} GB" if gb else f"{d.name:<12} NO WEIGHTS: make it again")
"""
code(CHECK)

md("""
## 3. Accuracy of the real checkpoints in vLLM
Same questions as BF16. *Marlin* is the normal kernel for the INT4 checkpoints. For FP8 it would mean that the GPU has no
native FP8.
""")
code("!python -m quantguard realcheck --checkpoints fp8_ct int4_awq int4_gptq")

md("""
## 4. NVFP4, simulated (optional)
Accuracy only, with ModelOpt: native NVFP4 needs a Blackwell GPU. Slow, because it runs in Hugging Face.
""")
code("!python -m quantguard ptq")

md("""
## 5. FP8 KV cache on long agent traces
The last request needs a tracking number returned many turns (4k to 28k tokens) earlier.
""")
code("!python -m quantguard kvcache")

md("""
## 6. Load tests
Starts `vllm serve` for one checkpoint at a time, checks the chat template (`--with-eval`), and sweeps concurrency.
All four must run on the same kind of GPU, and speeds from different GPUs must not be compared.
""")
code("""
for ck in ["ft_bf16", "fp8_ct", "int4_awq", "int4_gptq"]:
    !python -m quantguard bench --ckpt {ck} --with-eval
""")
md("Read the report now, before paying for anything. Then end the GPU session: the rest needs only a CPU.")
code("!python -m quantguard report")
code("""
from google.colab import drive
drive.flush_and_unmount()          # then check the files on the web, and: Runtime > Disconnect and delete runtime
""")

md("""
## 7. Parasail: real hosting, with a hard spending limit
**Check the billing page first.** Parasail's docs say a new account is charged **$25** when a card is added, and that the card is
charged again when the credit falls to **$5**. The guard stops at (credit - $5.50), and never above $15 in total.

What we learned there:
- **H100 was not offered**, so this uses one **H200** ($3.25/h). A run took about 5 minutes.
- **A deployment refuses more than about 16 requests at once** (HTTP 429), and the API has no setting for it. Heavier load is
  tested with few requests that carry several prompts each.
- **"ONLINE" does not mean ready.** The test waits until requests really get through.

Don't create deployments on the website: the guard can't stop or count them, and the default auto-pause there is 8 hours.
Steps A to C are free.
""")
code("""
# A. once only: your credit as shown on the billing page. The record can't be reset.
CREDIT = 0                        # <- change
!python -m quantguard parasail budget --init-balance {CREDIT}
""")
code("""
# B. upload to PRIVATE Hugging Face repos. Each line must end with the size of the weights.
HF_USER = "your-hf-username"      # <- change (again in every session)
!python -m quantguard parasail push --ckpt ft_bf16 --model {HF_USER}/qg-bf16
!python -m quantguard parasail push --ckpt fp8_ct --model {HF_USER}/qg-fp8
!python -m quantguard parasail push --ckpt int4_gptq --model {HF_USER}/qg-int4-gptq
""")
md("""
Now create `HF_READ_TOKEN` on Hugging Face: Settings > Access Tokens > Create new token > **Fine-grained**, leave the user
permissions empty, and under *Repository permissions* give read access to these three repos. Save it in Colab Secrets, run the
secrets cell of section 0 again, and check it:
""")
code("""
from huggingface_hub import HfApi
for r in ("qg-bf16", "qg-fp8", "qg-int4-gptq"):
    try:
        HfApi(token=os.environ["HF_READ_TOKEN"]).model_info(f"{HF_USER}/{r}")
        print(r, "OK")
    except Exception as e:
        print(r, "NO ACCESS:", type(e).__name__)
""")
code("""
# C. every check, nothing is created. All three must end with "dry run: every check passed"
DEVICE = "H200"                   # must be in the price list that this prints
LIMITS = "--set parasail.startup_minutes=10 --set parasail.test_minutes=10 --set parasail.billing_round_minutes=15"
!python -c "from quantguard.modeling import load_tokenizer, render; import os; t = load_tokenizer(os.environ['QG_RUN_DIR'] + '/ckpt/ft_bf16'); print(render(t, [{'role': 'user', 'content': 'hi'}]))"
!python -m quantguard {LIMITS} parasail run --model {HF_USER}/qg-bf16 --ckpt ft_bf16 --device {DEVICE} --label bf16-h200 --dry-run
!python -m quantguard {LIMITS} parasail run --model {HF_USER}/qg-fp8 --ckpt fp8_ct --device {DEVICE} --label fp8-h200 --dry-run
!python -m quantguard {LIMITS} parasail run --model {HF_USER}/qg-int4-gptq --ckpt int4_gptq --device {DEVICE} --label gptq-h200 --dry-run
""")
md("""
**D. The next three cells cost money**, at most about $1.63 each. Change `PAY` to `True` in one cell at a time, with the Parasail
dashboard open. Start the next one only when:
- the output ends with **"OFFLINE: billing stopped"** and the dashboard agrees;
- the speed lines show `errors 0` (a few refused requests at `c= 16` are acceptable, and make that row unusable);
- `completions exact` is about 0.80 or higher.

If Colab disconnects, or the output says it could not confirm the stop, **pause the deployment in the dashboard at once**.
A label can be used only once, so use a new one for a repeat.
""")
for ck, repo, label in (("ft_bf16", "qg-bf16", "bf16-h200"), ("fp8_ct", "qg-fp8", "fp8-h200"),
                        ("int4_gptq", "qg-int4-gptq", "gptq-h200")):
    code(f"""
PAY = False
if PAY:
    !python -m quantguard {{LIMITS}} parasail run --model {{HF_USER}}/{repo} --ckpt {ck} --device {{DEVICE}} --label {label} --yes
""")
code("!python -m quantguard parasail budget")

md("## 8. Report")
code("""
!python -m quantguard report
import os
from IPython.display import Markdown, Image, display
rep = os.path.join(os.environ["QG_RUN_DIR"], "report")
display(Markdown(open(os.path.join(rep, "REPORT.md")).read()))
for f in ["token_roles.png", "kv_recall.png", "throughput.png", "ttft_p95.png"]:
    p = os.path.join(rep, f)
    if os.path.exists(p):
        display(Image(p))
""")
md("""
Finish up:
1. Download `qg_full/report` and `qg_full/results` from Drive into the repo. `.gitignore` keeps weights and dataset files out.
2. Fill in `FAILURES.md` with what broke.
3. Delete the token `HF_READ_TOKEN` on Hugging Face, and the Parasail deployments if you no longer need them:
   `python -m quantguard parasail delete --id <id>`.
""")

nb["cells"] = C
nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": []},
                  "kernelspec": {"display_name": "Python 3", "name": "python3"}}
nbf.write(nb, "notebooks/QuantGuard_Colab.ipynb")
print("wrote notebooks/QuantGuard_Colab.ipynb")
