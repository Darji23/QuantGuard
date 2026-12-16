"""Optional: make an FP8 checkpoint in compressed-tensors format with llm-compressor (FP8_DYNAMIC, no calibration).

This is the FP8 format Parasail documents, so it is the one to deploy. Run `realcheck` and `bench` on it like on any other
checkpoint: it is not the same quantization as the ModelOpt `fp8` export, and its quality is measured separately.
llm-compressor and vLLM should live in separate environments, so run this in its own venv:

    python -m venv /content/llmc && /content/llmc/bin/pip -q install llmcompressor
    /content/llmc/bin/python scripts/fp8_llmcompressor.py /content/qg_run/ckpt/ft_bf16 /content/qg_run/ckpt/fp8_ct
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantguard.provenance import ckpt_id, write_meta
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

src, dst = sys.argv[1], sys.argv[2]
model = AutoModelForCausalLM.from_pretrained(src, torch_dtype="auto")
tok = AutoTokenizer.from_pretrained(src)
recipe = QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"])
oneshot(model=model, recipe=recipe)
model.save_pretrained(dst, save_compressed=True)
tok.save_pretrained(dst)
write_meta(dst, kind="quantized", format="FP8_DYNAMIC compressed-tensors", source_id=ckpt_id(src))
print("saved", dst)
