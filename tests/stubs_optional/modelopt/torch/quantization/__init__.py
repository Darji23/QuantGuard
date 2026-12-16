import torch

FP8_DEFAULT_CFG = {"bits": 8}
INT4_AWQ_CFG = {"bits": 4}
NVFP4_DEFAULT_CFG = {"bits": 4, "cuda": True}


def quantize(model, cfg, loop):
    if cfg.get("cuda") and not torch.cuda.is_available():
        raise RuntimeError("stub: NVFP4 needs CUDA")
    loop(model)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.ndim == 2 and "proj" in n:
                step = p.abs().max() / 2 ** (cfg["bits"] - 1)
                p.copy_((p / step).round() * step)
    return model
