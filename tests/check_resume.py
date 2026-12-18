"""Fine-tune twice: once straight through, once interrupted and continued. Both must give identical weights.
Also checks that the memory-saving loss equals the model's own loss and gradient."""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from quantguard import finetune as F  # noqa: E402
from quantguard.config import load_config  # noqa: E402
from quantguard.modeling import load_model, load_tokenizer  # noqa: E402

cfg = load_config("tests/smoke.yaml", ["run_dir=tests/run_resume", "finetune.eval_base=false", "finetune.eval_after=false",
                                       "finetune.grad_accum=2", "finetune.batch_size=4"])


def weights():
    return load_file(cfg.ckpt("ft_bf16") / "model.safetensors")


F.run(cfg)
straight = weights()
assert F.run(cfg) is None, "a finished fine-tune must not be repeated"
shutil.rmtree(cfg.ckpt("ft_bf16"))

real_save, saves = F._save_state, []


def save_then_die(*a, **k):
    real_save(*a, **k)
    saves.append(k["step"])
    if len(saves) == 2:
        raise KeyboardInterrupt


F._save_state = save_then_die
try:
    F.run(cfg)
    sys.exit("the interruption did not happen")
except KeyboardInterrupt:
    pass
F._save_state = real_save
torch.manual_seed(12345)                      # the continued run must not depend on the state of this process
F.run(cfg)
resumed = weights()
assert all(torch.equal(straight[k], resumed[k]) for k in straight), "resumed training gave different weights"

tok = load_tokenizer(cfg["model"]["base_id"])
m = load_model(cfg["model"]["base_id"], "float32", train=True)
ids = torch.randint(5, 300, (3, 40))
mask = torch.ones_like(ids)
labels = ids.clone()
labels[0, :30], labels[1, :12], labels[2, :25] = -100, -100, -100
labels[1, 35:], mask[1, 35:] = -100, 0
grads = []
for fn in (lambda: m(input_ids=ids, attention_mask=mask, labels=labels).loss, lambda: F._answer_loss(m, ids, mask, labels)):
    m.zero_grad()
    loss = fn()
    loss.backward()
    grads.append((loss.item(), torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])))
assert abs(grads[0][0] - grads[1][0]) < 1e-5 and torch.allclose(grads[0][1], grads[1][1], atol=1e-6)
print(f"RESUME OK: interrupted at step {saves[-1]}, identical weights; loss and gradient match the model's own")
