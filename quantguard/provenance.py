"""Where did this file come from? Content ids for checkpoints, splits and results (standard library only).

Every derived checkpoint and result records the id of the BF16 checkpoint and the data splits it came from, so an old
file can never be silently compared with a new model.
"""
import hashlib
import json
from pathlib import Path

META = "qg_meta.json"


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:16]


def ckpt_id(path) -> str:
    """Id from the checkpoint's weights (sampled evenly through each file). Independent of name and timestamps."""
    path = Path(path)
    files = sorted(path.glob("*.safetensors")) or sorted(path.glob("*.bin"))
    if not files:
        return f"id:{path}"                      # a Hugging Face model id, not a local folder
    h = hashlib.sha256()
    if (path / "config.json").exists():
        h.update((path / "config.json").read_bytes())
    for f in files:
        size = f.stat().st_size
        h.update(f"{f.name}:{size}".encode())
        with open(f, "rb") as fh:
            for i in range(64):
                fh.seek(size * i // 64)
                h.update(fh.read(65536))
    return h.hexdigest()[:16]


def write_meta(path, **meta):
    (Path(path) / META).write_text(json.dumps(meta, indent=2, default=str))


def read_meta(path) -> dict:
    p = Path(path) / META
    return json.loads(p.read_text()) if p.exists() else {}
