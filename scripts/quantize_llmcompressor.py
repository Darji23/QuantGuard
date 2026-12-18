"""Make a real low-bit checkpoint in compressed-tensors format with llm-compressor: FP8, INT4-AWQ or INT4-GPTQ.

These are the checkpoints that vLLM and Parasail serve. Run it in its own environment:

    pip install virtualenv && virtualenv /content/llmc && /content/llmc/bin/pip install llmcompressor==0.16.0
    python -m quantguard calib                                              # in the normal environment, once
    /content/llmc/bin/python scripts/quantize_llmcompressor.py fp8  $QG_RUN_DIR     -> ckpt/fp8_ct
    /content/llmc/bin/python scripts/quantize_llmcompressor.py awq  $QG_RUN_DIR     -> ckpt/int4_awq
    /content/llmc/bin/python scripts/quantize_llmcompressor.py gptq $QG_RUN_DIR     -> ckpt/int4_gptq

AWQ and GPTQ get the same calibration sequences in the same order (unlabeled prompts with the BF16 model's own answers,
one per batch, so without padding) and exactly the same number format, written out below instead of relying on presets
whose defaults differ between methods and versions. So a difference between them comes from the method.
"""
import argparse
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from transformers import AutoModelForCausalLM, AutoTokenizer

from quantguard.provenance import ckpt_id, write_meta

NAMES = {"fp8": "fp8_ct", "awq": "int4_awq", "gptq": "int4_gptq"}


def int4():
    """INT4 weights, symmetric, one scale per 128 weights; activations stay BF16 (W4A16)."""
    weights = QuantizationArgs(num_bits=4, type="int", symmetric=True, strategy="group", group_size=128,
                               observer="memoryless_minmax")
    return {"group_0": QuantizationScheme(targets=["Linear"], weights=weights)}


def recipe(method):
    if method == "fp8":          # 8-bit weights and activations; activation scales are computed at run time, no data needed
        return [QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"])]
    if method == "gptq":
        return [GPTQModifier(config_groups=int4(), ignore=["lm_head"])]
    from llmcompressor.modifiers.transform.awq import AWQModifier
    return [AWQModifier(), QuantizationModifier(config_groups=int4(), ignore=["lm_head"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=sorted(NAMES))
    ap.add_argument("run_dir", type=Path)
    a = ap.parse_args()
    src, dst = a.run_dir / "ckpt" / "ft_bf16", a.run_dir / "ckpt" / NAMES[a.method]
    source_id = ckpt_id(src)
    kw = {}
    if a.method != "fp8":
        calib = a.run_dir / "data" / "calib_tokens.json"
        if not calib.exists():
            sys.exit(f"{calib} not found: run `python -m quantguard calib` first")
        data = json.loads(calib.read_text())
        if data["source_id"] != source_id:
            sys.exit("the calibration data was made with another BF16 checkpoint: run `python -m quantguard calib` again")
        rows = [{"input_ids": torch.tensor([s]), "attention_mask": torch.ones(1, len(s), dtype=torch.long)}
                for s in data["sequences"]]
        kw = {"dataset": torch.utils.data.DataLoader(rows, batch_size=1, shuffle=False, collate_fn=lambda b: b[0]),
              "num_calibration_samples": len(rows), "max_seq_length": max(len(s) for s in data["sequences"])}

    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16)
    if torch.cuda.is_available():
        model = model.to("cuda")
    tok = AutoTokenizer.from_pretrained(src)
    oneshot(model=model, recipe=recipe(a.method), **kw)

    tmp = dst.with_name(dst.name + "_unfinished")          # an interrupted save must not look like a checkpoint
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, save_compressed=True)
    tok.save_pretrained(tmp)
    try:
        version = importlib.metadata.version("llmcompressor")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    write_meta(tmp, kind="quantized", format=f"{a.method} compressed-tensors", source_id=source_id, llmcompressor=version)
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)
    size = sum(f.stat().st_size for f in dst.glob("*.safetensors")) / 1e9
    print(f"saved {dst} ({size:.2f} GB)")


if __name__ == "__main__":
    main()
