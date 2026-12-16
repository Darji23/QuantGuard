"""Model / tokenizer loading, chat-template rendering and batched greedy generation (Hugging Face backend)."""
import gc

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_tokenizer(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(path, dtype="bfloat16", device=None, train=False):
    from transformers import AutoModelForCausalLM
    dt = DTYPES[dtype] if isinstance(dtype, str) else dtype
    if DEVICE == "cpu" and dt == torch.bfloat16 and not train:
        dt = torch.float32            # CPU smoke tests: bf16 matmuls are slow/unsupported on some CPUs
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dt)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dt)
    model = model.to(device or DEVICE)
    model.train(train)
    if not train:
        model.requires_grad_(False)
    gc_ = model.generation_config
    gc_.do_sample, gc_.temperature, gc_.top_p, gc_.top_k = False, None, None, None
    return model


def render(tok, messages, add_generation_prompt=True):
    """Apply the chat template with thinking switched off (Qwen3). Other templates ignore the extra flag."""
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


def turn_end(tok):
    """The text that closes an assistant turn in this chat template (e.g. '<|im_end|>' for Qwen)."""
    mark = "QGMARK123"
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": mark}]
    full = render(tok, msgs, add_generation_prompt=False)
    end = full[full.index(mark) + len(mark):].rstrip()
    return end or (tok.eos_token or "")


def stop_token_ids(tok, model=None):
    ids = set()
    end = turn_end(tok)
    t = tok(end, add_special_tokens=False).input_ids
    if len(t) == 1:
        ids.add(t[0])
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    if model is not None:
        g = model.generation_config.eos_token_id
        ids.update(g if isinstance(g, (list, tuple)) else ([g] if g is not None else []))
    return sorted(ids)


def strip_output(text, end):
    if end and end in text:
        text = text.split(end)[0]
    return text.strip()


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens=160, batch_size=32, desc="gen"):
    """Greedy generation for a list of already-rendered prompt strings. Returns decoded completions."""
    model.eval()
    tok.padding_side = "left"
    eos = stop_token_ids(tok, model)
    end = turn_end(tok)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outs = [None] * len(prompts)
    dev = next(model.parameters()).device
    use_amp = dev.type == "cuda" and next(model.parameters()).dtype == torch.float32
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id, eos_token_id=eos)
        new = gen[:, enc["input_ids"].shape[1]:]
        for j, i in enumerate(idx):
            outs[i] = strip_output(tok.decode(new[j], skip_special_tokens=False)
                                   .replace(tok.pad_token or "\x00", ""), end)
        if (b // batch_size) % 5 == 0:
            print(f"  [{desc}] {min(b + batch_size, len(order))}/{len(order)}", flush=True)
    tok.padding_side = "right"
    return outs
