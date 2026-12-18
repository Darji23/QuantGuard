"""Tool-call parsing, scoring and statistics (standard library only, so it can be unit-tested anywhere)."""
import json
import math
import re
from collections import Counter

_THINK = re.compile(r"<think>.*?</think>", re.S)


def parse_calls(text):
    """Return a list of {"name", "arguments"} or None if the output isn't a valid tool-call list."""
    t = _THINK.sub("", text or "").strip()
    t = t.replace("<tool_call>", "").replace("</tool_call>", "").strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("\n") + 1:] if "\n" in t else t
    start = min([i for i in (t.find("["), t.find("{")) if i >= 0], default=-1)
    if start < 0:
        return None
    end = max(t.rfind("]"), t.rfind("}"))
    try:
        obj = json.loads(t[start:end + 1])
    except (ValueError, RecursionError):
        return None
    if isinstance(obj, dict):
        obj = [obj]
    if not isinstance(obj, list) or not all(isinstance(c, dict) and isinstance(c.get("name"), str) for c in obj):
        return None
    out = []
    for c in obj:
        args = c.get("arguments", c.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                pass
        out.append({"name": c["name"], "arguments": args})
    return out


def _norm(v):
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, dict):
        return {str(k): _norm(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_norm(x) for x in v]
    return v


def _canon(call):
    return json.dumps({"name": call["name"], "arguments": _norm(call.get("arguments") or {})}, sort_keys=True)


def score_one(pred_text, gold_calls):
    calls = parse_calls(pred_text)
    if calls is None:
        return {"valid": 0, "names": 0, "exact": 0}
    names = Counter(c["name"] for c in calls) == Counter(c["name"] for c in gold_calls)
    exact = Counter(_canon(c) for c in calls) == Counter(_canon(c) for c in gold_calls)
    return {"valid": 1, "names": int(names), "exact": int(exact)}


def _bfcl_text(s):
    """BFCL compares strings without case, spaces and , . / - _ * ^, and treats both quote marks as equal."""
    return re.sub(r"[ ,./\-_*^]", "", s).lower().replace("'", '"')


def _bfcl_match(v, gold):
    if isinstance(gold, dict):                 # a nested object: each field has its own list of accepted values
        return (isinstance(v, dict) and set(v) <= set(gold)
                and all(_bfcl_accepts(v[k], opts) if k in v else "" in opts for k, opts in gold.items()))
    if isinstance(gold, list):
        return isinstance(v, list) and len(v) == len(gold) and all(_bfcl_match(a, b) for a, b in zip(v, gold))
    if isinstance(gold, str):
        return isinstance(v, str) and _bfcl_text(v) == _bfcl_text(gold)
    if isinstance(gold, bool) or isinstance(v, bool):
        return isinstance(gold, bool) and isinstance(v, bool) and v == gold
    return isinstance(v, (int, float)) and v == gold if gold is not None else v is None


def _bfcl_accepts(v, options):
    return any(_bfcl_match(v, o) for o in options)


def _bfcl_call_ok(call, gold):
    """gold = {function name: {argument: [accepted values]}}; "" among the values means the argument may be left out."""
    (name, params), = gold.items()
    return call["name"] == name and _bfcl_match(call["arguments"] or {}, params)


def score_bfcl(pred_text, gold_calls):
    """Our implementation of BFCL's single-turn rules. Calls may come in any order; each gold call is used once."""
    calls = parse_calls(pred_text)
    if calls is None:
        return {"valid": 0, "names": 0, "exact": 0}
    names = Counter(c["name"] for c in calls) == Counter(n for g in gold_calls for n in g)
    owner = {}                                  # gold index -> call index (bipartite matching)

    def place(i, seen):
        for j, g in enumerate(gold_calls):
            if j not in seen and _bfcl_call_ok(calls[i], g):
                seen.add(j)
                if j not in owner or place(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    exact = len(calls) == len(gold_calls) and all(place(i, set()) for i in range(len(calls)))
    return {"valid": 1, "names": int(names), "exact": int(exact)}


def score_toolcalls(preds, examples):
    if len(preds) != len(examples):
        raise ValueError(f"{len(preds)} predictions for {len(examples)} examples")
    rows = [score_bfcl(p, ex["accept"]) if "accept" in ex else score_one(p, ex["answers"])
            for p, ex in zip(preds, examples)]
    n = max(1, len(rows))
    res = {"n": len(rows),
           "valid_json": sum(r["valid"] for r in rows) / n,
           "name_acc": sum(r["names"] for r in rows) / n,
           "exact_acc": sum(r["exact"] for r in rows) / n,
           "exact_vec": [r["exact"] for r in rows]}      # per example, for paired tests
    groups = {}
    for r, ex in zip(rows, examples):
        if ex.get("slice"):
            groups.setdefault(ex["slice"], []).append(r["exact"])
    res["slices"] = {k: {"n": len(v), "exact_acc": sum(v) / len(v)} for k, v in sorted(groups.items())}
    return res


def same_calls(a_text, b_text):
    """Do two outputs encode the same tool calls? (used for label-free failure mining)"""
    a, b = parse_calls(a_text), parse_calls(b_text)
    if a is None or b is None:
        return a is None and b is None and (a_text or "").strip() == (b_text or "").strip()
    return Counter(_canon(c) for c in a) == Counter(_canon(c) for c in b)


def agreement(a_lists, b_lists):
    """Share of equal entries in two lists of rows. Different shapes are an error, never a low score."""
    if [len(r) for r in a_lists] != [len(r) for r in b_lists] or not a_lists:
        raise ValueError("cannot compare: the two sides have different shapes")
    total = sum(len(r) for r in a_lists)
    return sum(x == y for ra, rb in zip(a_lists, b_lists) for x, y in zip(ra, rb)) / total


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def wilson(p, n, z=1.96):
    """95% confidence interval for a proportion."""
    if not n:
        return (0.0, 1.0)
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, mid - half), min(1.0, mid + half))


def paired(base_vec, vec):
    """Compare two configs on the SAME examples: change in accuracy, its 95% interval, and McNemar's exact p-value."""
    if len(base_vec) != len(vec) or not vec:
        raise ValueError("paired comparison needs the same examples on both sides")
    n = len(vec)
    lost = sum(b == 1 and v == 0 for b, v in zip(base_vec, vec))
    won = sum(b == 0 and v == 1 for b, v in zip(base_vec, vec))
    diff = (won - lost) / n
    # Agresti-Min interval (half a count added to both kinds of change): stays honest when few or no answers changed
    mid = (won - lost) / (n + 2)
    se = math.sqrt(((won + lost + 1) / (n + 2) - mid ** 2) / (n + 2))
    m, k = won + lost, min(won, lost)
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
    return {"n": n, "lost": lost, "won": won, "diff": diff, "ci": [max(-1.0, mid - 1.96 * se), min(1.0, mid + 1.96 * se)], "p": p}


def holm(pvals):
    """Holm-adjusted p-values, for testing several configs against the same baseline."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    out, prev = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        prev = max(prev, min(1.0, (len(pvals) - rank) * pvals[i]))
        out[i] = prev
    return out
