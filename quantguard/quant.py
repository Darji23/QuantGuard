"""NVIDIA ModelOpt helpers: fake-quantize a model for a format, calibrate it, and export a real checkpoint."""
import shutil
from pathlib import Path

import torch

from quantguard.provenance import write_meta

# format name -> ModelOpt config name
FORMATS = {
    "fp8": "FP8_DEFAULT_CFG",                 # W8A8 FP8 (per-tensor), Hopper/Ada/Blackwell
    "nvfp4": "NVFP4_DEFAULT_CFG",             # W4A4 NVFP4, Blackwell
    "nvfp4_awq": "NVFP4_AWQ_LITE_CFG",        # NVFP4 with AWQ-lite pre-scaling
    "int4_awq": "INT4_AWQ_CFG",               # W4A16 INT4 group-128 AWQ (simulated quality only, see README)
    "w4a16_nvfp4": "W4A16_NVFP4_CFG",         # NVFP4 weights, BF16 activations
    "int8_sq": "INT8_SMOOTHQUANT_CFG",
}


def get_cfg(fmt):
    import modelopt.torch.quantization as mtq
    name = FORMATS.get(fmt, fmt)
    if not hasattr(mtq, name):
        raise ValueError(f"ModelOpt {getattr(__import__('modelopt'), '__version__', '?')} has no {name}. "
                         f"Available: {[n for n in dir(mtq) if n.endswith('_CFG')]}")
    return getattr(mtq, name)


def calib_loop(batches):
    """batches: list of (input_ids, attention_mask) tensors on the model's device."""
    def loop(model):
        dev = next(model.parameters()).device
        use_amp = dev.type == "cuda" and next(model.parameters()).dtype == torch.float32
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for ids, mask in batches:
                model(input_ids=ids.to(dev), attention_mask=mask.to(dev))
    return loop


def quantize(model, fmt, batches):
    import modelopt.torch.quantization as mtq
    model = mtq.quantize(model, get_cfg(fmt), calib_loop(batches))
    return model


def quant_summary(model):
    import modelopt.torch.quantization as mtq
    try:
        from modelopt.torch.quantization.nn import TensorQuantizer
        n = sum(1 for m in model.modules() if isinstance(m, TensorQuantizer) and m.is_enabled)
        return {"enabled_quantizers": n}
    except Exception:   # noqa: BLE001
        return {}


def export(model, tok, out_dir, source_id, fmt, dtype=torch.bfloat16):
    """Write a deployable checkpoint (ModelOpt HF format, loadable by vLLM / SGLang / TensorRT-LLM)."""
    from modelopt.torch.export import export_hf_checkpoint
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    if next(model.parameters()).dtype != dtype:
        model = model.to(dtype)
    with torch.inference_mode():
        export_hf_checkpoint(model, export_dir=str(out))
    tok.save_pretrained(out)
    try:
        model.generation_config.save_pretrained(out)
    except Exception:   # noqa: BLE001
        pass
    write_meta(out, kind="quantized", format=fmt, source_id=source_id)
    print(f"[export] {out}")
    return out
