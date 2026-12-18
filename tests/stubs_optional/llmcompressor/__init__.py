"""Stand-in for llm-compressor, used by the smoke test only when it is not installed: rounds weights, checks the inputs."""
import torch


def oneshot(model, recipe, dataset=None, num_calibration_samples=None, max_seq_length=None):
    bits = 8 if dataset is None else 4
    if dataset is not None:
        n = 0
        for batch in dataset:
            assert batch["input_ids"].shape == batch["attention_mask"].shape and batch["input_ids"].shape[0] == 1
            assert batch["input_ids"].shape[1] <= max_seq_length
            model(**{k: v.to(model.device) for k, v in batch.items()})
            n += 1
        assert n == num_calibration_samples
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 2 and "proj" in name:
                step = p.abs().max() / 2 ** (bits - 1)
                p.copy_((p / step).round() * step)
    save = model.save_pretrained
    model.save_pretrained = lambda d, save_compressed=False: save(d)
