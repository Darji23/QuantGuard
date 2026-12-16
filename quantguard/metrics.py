"""Quality metrics.

- Tool-call parsing, scoring and statistics live in scoring.py.
- Token-role KL: teacher-forced KL(reference || model) on the gold answer, grouped by token role.
- General ability: perplexity, KL and top-1 agreement vs the reference on WikiText.
"""
import math
from collections import Counter, defaultdict

import torch
import torch.nn.functional as F

from quantguard.data import LABELS, messages_for, serialize_calls
from quantguard.modeling import render, turn_end

# ---------------------------------------------------------------------------
# Teacher-forced sequences with per-token role labels
# ---------------------------------------------------------------------------
def labelled_sequence(tok, ex):
    """prompt ids + answer ids, and one role label per answer token ('end' for the turn-closing tokens)."""
    prompt = render(tok, messages_for(ex))
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    text, char_labels = serialize_calls(ex["answers"])
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    a_ids = list(enc.input_ids)
    labels = []
    for s, e in enc.offset_mapping:
        span = char_labels[s:e] or ["syntax"]
        labels.append(Counter(span).most_common(1)[0][0])
    end_ids = tok(turn_end(tok), add_special_tokens=False).input_ids
    return p_ids, a_ids + end_ids, labels + ["end"] * len(end_ids)


def _pad_right(seqs, pad_id):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return ids, mask


def _logits(model, ids, mask):
    dev = next(model.parameters()).device
    use_amp = dev.type == "cuda" and next(model.parameters()).dtype == torch.float32
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        return model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).logits.float()


@torch.no_grad()
def token_role_kl(model, ref, tok, examples, batch_size=8):
    """KL(ref || model) and top-1 flip rate on the gold answer tokens, grouped by token role."""
    model.eval()
    ref.eval()
    sums = defaultdict(lambda: [0.0, 0, 0])      # role -> [kl_sum, flips, count]
    seqs = [labelled_sequence(tok, ex) for ex in examples]
    for b in range(0, len(seqs), batch_size):
        chunk = seqs[b:b + batch_size]
        full = [p + a for p, a, _ in chunk]
        ids, mask = _pad_right(full, tok.pad_token_id)
        lq = _logits(model, ids, mask)
        lr = _logits(ref, ids, mask).to(lq.device)
        for i, (p, a, labs) in enumerate(chunk):
            pos = torch.arange(len(p) - 1, len(p) + len(a) - 1, device=lq.device)   # positions predicting answer
            lpq = F.log_softmax(lq[i, pos], -1)
            lpr = F.log_softmax(lr[i, pos], -1)
            kl = (lpr.exp() * (lpr - lpq)).sum(-1).tolist()
            flip = (lpr.argmax(-1) != lpq.argmax(-1)).tolist()
            for k, lab in enumerate(labs):
                s = sums[lab]
                s[0] += kl[k]
                s[1] += int(flip[k])
                s[2] += 1
    out = {}
    tot = [0.0, 0, 0]
    for lab in LABELS:
        if lab in sums:
            s = sums[lab]
            out[lab] = {"kl": s[0] / s[2], "flip_rate": s[1] / s[2], "tokens": s[2]}
            tot = [tot[0] + s[0], tot[1] + s[1], tot[2] + s[2]]
    out["all"] = {"kl": tot[0] / max(1, tot[2]), "flip_rate": tot[1] / max(1, tot[2]), "tokens": tot[2]}
    return out


@torch.no_grad()
def general_kl(model, ref, chunks, batch_size=4):
    """Perplexity of model and ref, KL(ref || model) and top-1 agreement on token chunks (lists of ids)."""
    model.eval()
    ref.eval()
    nll_q = nll_r = kl = agree = 0.0
    n = 0
    for b in range(0, len(chunks), batch_size):
        ids = torch.tensor(chunks[b:b + batch_size])
        mask = torch.ones_like(ids)
        lq = F.log_softmax(_logits(model, ids, mask)[:, :-1], -1)
        lr = F.log_softmax(_logits(ref, ids, mask)[:, :-1], -1).to(lq.device)
        tgt = ids[:, 1:].to(lq.device)
        nll_q += -lq.gather(-1, tgt[..., None]).sum().item()
        nll_r += -lr.gather(-1, tgt[..., None]).sum().item()
        kl += (lr.exp() * (lr - lq)).sum().item()
        agree += (lr.argmax(-1) == lq.argmax(-1)).sum().item()
        n += tgt.numel()
        del lq, lr
    return {"ppl": math.exp(nll_q / n), "ppl_ref": math.exp(nll_r / n), "kl": kl / n, "top1_agree": agree / n}


@torch.no_grad()
def top1_lists(model, chunks, batch_size=4):
    """Reference top-1 prediction per position (for comparing an HF model with vLLM's prompt_logprobs)."""
    out, nll, n = [], 0.0, 0
    for b in range(0, len(chunks), batch_size):
        ids = torch.tensor(chunks[b:b + batch_size])
        lp = F.log_softmax(_logits(model, ids, torch.ones_like(ids))[:, :-1], -1)
        tgt = ids[:, 1:].to(lp.device)
        nll += -lp.gather(-1, tgt[..., None]).sum().item()
        n += tgt.numel()
        out += lp.argmax(-1).tolist()
    return out, math.exp(nll / n)

