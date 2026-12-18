"""Generates notebooks/QuantGuard_Colab.ipynb (run from the project root)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# QuantGuard on Colab L4

**Does quantization break what the customer fine-tuned, and what does it save?** BF16 against FP8, INT4-AWQ and INT4-GPTQ.

Runtime: **Runtime > Change runtime type > L4**. Run the cells top to bottom, one at a time.
Everything is saved on Drive, so you can stop and continue in a new session: run section 0 again, then go on where you were.

Before you start:
1. Accept the terms of the [xLAM dataset](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) on Hugging Face.
2. In Colab's **Secrets** panel (key icon), add `HF_TOKEN` (write access, so you can push checkpoints),
   `HF_READ_TOKEN` (a separate fine-grained read-only token, the one Parasail gets) and `PARASAIL_API_KEY`, and allow this notebook to read them.
""")
md("## 0. Setup")
code("!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv")
md("""
Install vLLM first (it brings its own PyTorch), then the rest. **After this cell finishes, restart the session once**
(Runtime > Restart session) and continue with the next cell.
""")
code("""
!pip -q install vllm
!pip -q install "nvidia-modelopt[hf]" peft datasets accelerate httpx pyyaml
""")
md("Get the code from GitHub.")
code("""
!git clone -q https://github.com/Darji23/QuantGuard.git /content/quantguard || git -C /content/quantguard pull
%cd /content/quantguard
!python -c "import vllm, torch, modelopt; print('vllm', vllm.__version__, '| torch', torch.__version__, '| modelopt', modelopt.__version__)"
""")
md("""
Secrets, and where to keep results. Keep them on Drive (~25 GB): a Colab reset would otherwise wipe the checkpoints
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
        print(f"No {k} secret yet: the Parasail cells will need it.")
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
Tests first (a few minutes, no money): the leakage rules, the spending guard, and every stage with a tiny model.
Don't continue unless you see `SMOKE TEST PASSED`.
""")
code("!pip -q install pytest aiohttp && python -m pytest -q tests/test_logic.py 2>&1 | tail -3\n!bash tests/smoke_test.sh 2>&1 | tail -25")

md("""
## 1. The customer checkpoint
`prepare` downloads xLAM and BFCL and cuts leak-checked splits. `finetune` trains on **every** example that is left, which takes
**hours** on an L4. It saves its state every 200 steps: if Colab disconnects, run section 0 and the same cell again and it
continues. Read the "min left" in its progress lines.
""")
code("!python -m quantguard prepare")
code("!python -m quantguard finetune")
md("""
Did it work? This scores the model before and after fine-tuning in vLLM, on test, dev and BFCL.
`ft_bf16` should show a top-1 agreement of about 0.99 with Hugging Face. If it is clearly lower, stop here.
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
## 3. Accuracy of the real checkpoints in vLLM
Same questions as BF16. *Marlin* is the normal kernel for the INT4 checkpoints. For FP8 it would mean that the GPU has no
native FP8.
""")
code("!python -m quantguard realcheck --checkpoints fp8_ct int4_awq int4_gptq")

md("""
## 4. NVFP4, simulated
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
Run all four on the same kind of GPU.
""")
code("""
for ck in ["ft_bf16", "fp8_ct", "int4_awq", "int4_gptq"]:
    !python -m quantguard bench --ckpt {ck} --with-eval
""")
md("Read the report now, before paying for anything.")
code("!python -m quantguard report")

md("""
## 7. Parasail: one shot with $15
**Read this first.** Parasail's docs say a new account is charged **$25** when a card is added, and that the card is charged
again when the credit falls to **$5**. Check the billing page. The guard stops at (credit - $5.50), and never above $15.

Planned: two H100 runs, worst case about $2.75 each. Do steps A and B, read their output, and only then run C, one cell at
a time, with the Parasail dashboard open. Don't use "Run all".
""")
code("""
# A. free: your credit as shown in the dashboard (the record can't be reset), then push to PRIVATE repos
CREDIT = 0                        # <- change
HF_USER = "your-hf-username"      # <- change
!python -m quantguard parasail budget --init-balance {CREDIT}
!python -m quantguard parasail push --ckpt ft_bf16 --model {HF_USER}/qg-bf16
!python -m quantguard parasail push --ckpt fp8_ct --model {HF_USER}/qg-fp8
""")
code("""
# B. free: every check, nothing is created. Both must end with "dry run: every check passed"
!python -m quantguard parasail run --model {HF_USER}/qg-bf16 --ckpt ft_bf16 --device H100 --label bf16-h100 --dry-run
!python -m quantguard parasail run --model {HF_USER}/qg-fp8 --ckpt fp8_ct --device H100 --label fp8-h100 --dry-run
""")
md("""
**C. These two cells cost money.** Set `PAY = True` in a cell when you are ready. Wait for "OFFLINE: billing stopped" and
check the dashboard before starting the second one.
""")
code("""
PAY = False
if PAY:
    !python -m quantguard parasail run --model {HF_USER}/qg-bf16 --ckpt ft_bf16 --device H100 --label bf16-h100 --yes
""")
code("""
PAY = False
if PAY:
    !python -m quantguard parasail run --model {HF_USER}/qg-fp8 --ckpt fp8_ct --device H100 --label fp8-h100 --yes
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
Copy `RUN_DIR/report` and `RUN_DIR/results` into your GitHub repo, and fill in `FAILURES.md` with what broke.
Afterwards: delete the Parasail deployments (`python -m quantguard parasail delete --id <id>`) and revoke `HF_READ_TOKEN`.
""")

nb["cells"] = C
nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": []},
                  "kernelspec": {"display_name": "Python 3", "name": "python3"}}
nbf.write(nb, "notebooks/QuantGuard_Colab.ipynb")
print("wrote notebooks/QuantGuard_Colab.ipynb")
