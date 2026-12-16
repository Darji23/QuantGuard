"""Generates notebooks/QuantGuard_Colab_G4.ipynb (run from the project root)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# QuantGuard on Colab G4

**Does quantization break what the customer fine-tuned, can unlabeled QAD repair it, and what does it cost to serve?**

Runtime: **Runtime > Change runtime type > G4** (RTX PRO 6000 Blackwell). Run the cells top to bottom.
Every stage saves results to `RUN_DIR/results`, so you can stop and continue later (point `RUN_DIR` at Drive).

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
md("Upload `QuantGuard.zip` with the Files panel (or put it in Drive), then unzip it.")
code("""
import os
ZIP = "/content/QuantGuard.zip"          # or "/content/drive/MyDrive/QuantGuard.zip"
!unzip -q -o {ZIP} -d /content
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
    os.environ["QG_RUN_DIR"] = "/content/drive/MyDrive/qg_run"
else:
    os.environ["QG_RUN_DIR"] = "/content/qg_run"
print("results go to", os.environ["QG_RUN_DIR"])
""")
md("""
Tests first (a few minutes, no money): the leakage rules, the spending guard, and every stage with a tiny model.
Don't continue unless you see `SMOKE TEST PASSED`.
""")
code("!pip -q install pytest aiohttp && python -m pytest -q tests/test_logic.py 2>&1 | tail -3\n!bash tests/smoke_test.sh 2>&1 | tail -25")

md("""
## 1. The customer checkpoint
`prepare` downloads xLAM and cuts leak-checked train / calib / qad_pool / dev / test splits.
`finetune` LoRA-fine-tunes Qwen3-1.7B for tool calling and merges it to BF16 (`ckpt/ft_bf16`). It also scores the base
model and the fine-tuned model on the test split, so you can see the skill was learned.
""")
code("!python -m quantguard prepare")
code("!python -m quantguard finetune")

md("""
## 2. Post-training quantization: skill vs general damage
For each format (FP8, NVFP4, INT4-AWQ): calibrate on unlabeled prompts with the BF16 model's own answers, then measure
- tool-call accuracy (valid JSON, right function, exact call),
- KL on the gold answer tokens **by token role** (syntax, function name, argument key, string, number, ...),
- general KL / top-1 / perplexity on WikiText.

FP8 and NVFP4 are exported as real checkpoints for vLLM and Parasail.
""")
code("!python -m quantguard ptq")

md("""
## 3. Repair with QAD, using only unlabeled data
Train the NVFP4 student to match the BF16 teacher (KL), once per data source, with the same number of steps:
`generic` (WikiText), `domain` (tool prompts + teacher answers), `mined` (prompts where the PTQ model disagrees with the
teacher - no labels needed).
""")
code("!python -m quantguard repair --sources generic domain mined")

md("""
### FP8 in the format Parasail documents
Made with llm-compressor in its own environment. It is measured like every other checkpoint below.
""")
code("""
!pip -q install virtualenv && virtualenv -q /content/llmc
!/content/llmc/bin/pip -q install llmcompressor
!/content/llmc/bin/python scripts/fp8_llmcompressor.py $QG_RUN_DIR/ckpt/ft_bf16 $QG_RUN_DIR/ckpt/fp8_ct
""")

md("""
## 4. Real kernels in vLLM
Loads every exported checkpoint in vLLM and compares with the simulated numbers. The BF16 row is the bring-up check:
BF16 in vLLM should agree with BF16 in Hugging Face. Look at the printed kernel lines: *Marlin* or *emulation*
means the format is not running natively.
""")
code("!python -m quantguard realcheck")

md("""
## 5. KV-cache quantization on long agent traces
Long multi-turn traces (4k to 28k tokens) where the last request needs a tracking number returned many turns earlier.
Compares BF16 (`auto`), FP8 and NVFP4 KV cache: recall, and how many tokens fit in the KV cache.
""")
code("!python -m quantguard kvcache")

md("""
## 6. Load tests on the G4
Starts `vllm serve` for one checkpoint at a time, checks the chat template (`--with-eval`), and sweeps concurrency.
""")
code("""
for ck in ["ft_bf16", "fp8", "nvfp4", "fp8_ct"]:
    !python -m quantguard bench --ckpt {ck} --with-eval
""")
code("!python -m quantguard bench --ckpt ft_bf16 --kv fp8 --label local_ft_bf16_kv-fp8")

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
nbf.write(nb, "notebooks/QuantGuard_Colab_G4.ipynb")
print("wrote notebooks/QuantGuard_Colab_G4.ipynb")
