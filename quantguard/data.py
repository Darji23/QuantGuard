"""Datasets: tool-calling examples (xLAM or synthetic), WikiText, and long agent traces for the KV-cache test.

Every tool-calling example is a dict:
    {"id": str, "query": str, "tools": [tool schema dicts], "answers": [{"name": str, "arguments": {...}}]}
"""
import hashlib
import json
import random
import re
import string

SYSTEM_TMPL = (
    "You are a function-calling assistant. You can call these tools:\n{tools}\n\n"
    "Reply with ONLY a JSON list of tool calls, for example "
    '[{{"name": "tool_name", "arguments": {{"arg": "value"}}}}]. Reply [] if no tool fits.'
)

LABELS = ["syntax", "func_name", "arg_key", "string", "number", "literal", "end"]


# ---------------------------------------------------------------------------
# Prompts and labelled answers
# ---------------------------------------------------------------------------
def messages_for(ex):
    tools = json.dumps(ex["tools"], ensure_ascii=False)
    return [{"role": "system", "content": SYSTEM_TMPL.format(tools=tools)},
            {"role": "user", "content": ex["query"]}]


def serialize_calls(calls):
    """Serialize tool calls to the exact JSON text the model is trained to emit.

    Returns (text, char_labels): one label per character, used to group per-token KL by token role
    (JSON syntax, function names, argument keys, string values, numbers, literals).
    """
    pieces = []

    def emit(t, lab):
        pieces.append((t, lab))

    def value(v):
        if isinstance(v, dict):
            emit("{", "syntax")
            for i, (k, vv) in enumerate(v.items()):
                if i:
                    emit(", ", "syntax")
                emit(json.dumps(str(k), ensure_ascii=False), "arg_key")
                emit(": ", "syntax")
                value(vv)
            emit("}", "syntax")
        elif isinstance(v, list):
            emit("[", "syntax")
            for i, vv in enumerate(v):
                if i:
                    emit(", ", "syntax")
                value(vv)
            emit("]", "syntax")
        elif isinstance(v, str):
            emit(json.dumps(v, ensure_ascii=False), "string")
        elif isinstance(v, bool) or v is None:
            emit(json.dumps(v), "literal")
        else:
            emit(json.dumps(v), "number")

    emit("[", "syntax")
    for i, c in enumerate(calls):
        if i:
            emit(", ", "syntax")
        emit('{"name": ', "syntax")
        emit(json.dumps(c["name"], ensure_ascii=False), "func_name")
        emit(', "arguments": ', "syntax")
        value(c.get("arguments", {}) or {})
        emit("}", "syntax")
    emit("]", "syntax")
    text = "".join(t for t, _ in pieces)
    labels = [lab for t, lab in pieces for _ in t]
    return text, labels


# ---------------------------------------------------------------------------
# xLAM and a synthetic fallback
# ---------------------------------------------------------------------------
def _norm_tool(t):
    """xLAM stores parameters as {name: {type, description, default}}; keep it as-is but compact."""
    return {"name": t.get("name"), "description": t.get("description", ""), "parameters": t.get("parameters", {})}


def load_xlam(dataset_id, revision=None):
    from datasets import load_dataset
    ds = load_dataset(dataset_id, split="train", revision=revision)
    out = []
    for row in ds:
        try:
            tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
            answers = json.loads(row["answers"]) if isinstance(row["answers"], str) else row["answers"]
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(answers, list) or not all(isinstance(a, dict) and "name" in a for a in answers):
            continue
        out.append({"id": f"xlam-{row.get('id', len(out))}", "query": row["query"],
                    "tools": [_norm_tool(t) for t in tools], "answers": answers})
    return out


_CITIES = ["Paris", "Tokyo", "Austin", "Mumbai", "Berlin", "Toronto", "Seoul", "Lagos", "Lima", "Oslo"]
_CODES = ["USD", "EUR", "INR", "JPY", "GBP", "CAD"]
_TICKERS = ["NVDA", "AAPL", "MSFT", "AMZN", "TSLA", "AMD"]

_SYN_TOOLS = {
    "get_weather": {"name": "get_weather", "description": "Current weather for a city",
                    "parameters": {"city": {"type": "str"}, "unit": {"type": "str", "default": "celsius"}}},
    "convert_currency": {"name": "convert_currency", "description": "Convert an amount between currencies",
                         "parameters": {"amount": {"type": "float"}, "from_code": {"type": "str"},
                                        "to_code": {"type": "str"}}},
    "stock_price": {"name": "stock_price", "description": "Latest price of a stock ticker",
                    "parameters": {"ticker": {"type": "str"}}},
    "set_timer": {"name": "set_timer", "description": "Start a timer",
                  "parameters": {"minutes": {"type": "int"}, "label": {"type": "str"}}},
    "search_flights": {"name": "search_flights", "description": "Search flights",
                       "parameters": {"origin": {"type": "str"}, "destination": {"type": "str"},
                                      "nonstop": {"type": "bool"}}},
}


def _syn_example(rng, i):
    kind = rng.choice(list(_SYN_TOOLS))
    if kind == "get_weather":
        c = rng.choice(_CITIES); u = rng.choice(["celsius", "fahrenheit"])
        q, a = f"What's the weather in {c} in {u}?", {"city": c, "unit": u}
    elif kind == "convert_currency":
        amt = rng.choice([5, 12.5, 100, 250, 999]); f, t = rng.sample(_CODES, 2)
        q, a = f"Convert {amt} {f} to {t}.", {"amount": amt, "from_code": f, "to_code": t}
    elif kind == "stock_price":
        t = rng.choice(_TICKERS); q, a = f"How is {t} trading right now?", {"ticker": t}
    elif kind == "set_timer":
        m = rng.randint(1, 90); lab = rng.choice(["tea", "pasta", "focus", "laundry"])
        q, a = f"Set a {m} minute timer for {lab}.", {"minutes": m, "label": lab}
    else:
        o, d = rng.sample(_CITIES, 2); ns = rng.random() < 0.5
        q = f"Find {'nonstop ' if ns else ''}flights from {o} to {d}."
        a = {"origin": o, "destination": d, "nonstop": ns}
    tools = [_SYN_TOOLS[kind]] + [_SYN_TOOLS[k] for k in rng.sample([k for k in _SYN_TOOLS if k != kind], 2)]
    rng.shuffle(tools)
    return {"id": f"syn-{i}", "query": q, "tools": tools, "answers": [{"name": kind, "arguments": a}]}


def load_synthetic(n, seed=0):
    rng = random.Random(seed)
    return [_syn_example(rng, i) for i in range(n)]


# ---------------------------------------------------------------------------
# Second test: BFCL v3, single-turn Python categories (an independent dataset, never trained on)
# ---------------------------------------------------------------------------
BFCL_FILES = ("simple", "multiple", "parallel", "parallel_multiple")
_BFCL_TYPES = {"string": "str", "integer": "int", "boolean": "bool", "array": "list", "tuple": "list"}


def _bfcl_param(p, required):
    """One BFCL parameter in the style xLAM uses ("type": "int, optional"), so that the prompt format is the same."""
    out = {"description": p.get("description", ""),
           "type": _BFCL_TYPES.get(p.get("type"), p.get("type", "str")) + ("" if required else ", optional")}
    for k, v in p.items():
        if k not in ("type", "description", "optional", "properties", "required"):
            out[k] = v
    if "properties" in p:
        out["properties"] = {k: _bfcl_param(v, k in p.get("required", [])) for k, v in p["properties"].items()}
    return out


def bfcl_example(question, answer, category):
    tools = [{"name": f["name"], "description": f.get("description", ""),
              "parameters": {k: _bfcl_param(p, k in f["parameters"].get("required", []))
                             for k, p in f["parameters"]["properties"].items()}} for f in question["function"]]
    return {"id": f"bfcl-{question['id']}", "query": question["question"][0][0]["content"], "tools": tools,
            "answers": [], "accept": answer["ground_truth"], "slice": category.replace("_", " ")}


def load_bfcl(dataset_id, revision):
    from huggingface_hub import hf_hub_download
    out = []
    for cat in BFCL_FILES:
        q, a = (load_jsonl(hf_hub_download(dataset_id, f"{folder}BFCL_v3_{cat}.json", repo_type="dataset",
                                           revision=revision)) for folder in ("", "possible_answer/"))
        gold = {x["id"]: x for x in a}
        out += [bfcl_example(x, gold[x["id"]], cat) for x in q]
    return out


def synthetic_bfcl():
    """A few BFCL-shaped records, for the smoke test."""
    fn = {"name": "area.rectangle", "description": "Area of a rectangle", "parameters": {
        "type": "dict", "required": ["width", "height"], "properties": {
            "width": {"type": "integer", "description": "Width"}, "height": {"type": "integer", "description": "Height"},
            "unit": {"type": "string", "description": "Unit"}}}}
    return [bfcl_example({"id": f"simple_{i}", "question": [[{"role": "user", "content": f"rectangle {w} size please"}]],
                          "function": [fn]},
                         {"ground_truth": [{"area.rectangle": {"width": [i], "height": [2], "unit": ["m", ""]}}]}, "simple")
            for i, w in enumerate(("red", "blue", "green", "black", "white", "grey"))]


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
SPLITS = ["train", "calib", "qad_pool", "dev", "test"]
FILES = SPLITS + ["bfcl"]                # everything that is frozen together
UNLABELED = ("calib", "qad_pool")        # their gold answers are deleted before anything is saved


def norm_query(q):
    """Lower-case, digits masked, punctuation removed: 'Convert 5 USD' and 'convert 100 usd!' are the same query."""
    return " ".join(re.sub(r"[^\w#]+", " ", re.sub(r"\d+", "#", q.lower())).split())


def _too_similar(words, others, thresh):
    n = len(words)
    for o in others:
        m = len(o)
        if min(n, m) < thresh * max(n, m):
            continue
        k = len(words & o)
        if k >= thresh * (n + m - k):
            return True
    return False


def _held_out_functions(rows, frac, seed):
    names = {a["name"] for ex in rows for a in ex["answers"]}
    return {n for n in names
            if int(hashlib.sha256(f"{seed}:{n}".encode()).hexdigest(), 16) % 10_000 < frac * 10_000}


def build_splits(cfg, tok, render_fn):
    """Cut leak-free splits. Returns (splits, info).

    - repeated queries (ignoring case, punctuation and numbers) are used once only;
    - no train / calib / qad_pool query is a near-duplicate of a dev or test query, nor dev of test;
    - a share of FUNCTIONS is held out: they appear only in the "unseen" half of test, never in any other split, not
      even in a list of available tools. The report scores seen and unseen functions separately;
    - calib and qad_pool lose their gold answers here, so no later stage can use them;
    - the second test (BFCL) is protected in the same way: no other split has a near-duplicate of one of its queries.
    data.n_train = "all" trains on every example that is left after these rules.
    """
    d = cfg["data"]
    use_all = d["n_train"] == "all"
    sizes = {k: d[f"n_{k}"] for k in SPLITS if not (use_all and k == "train")}
    need = sum(sizes.values()) * (2 if use_all else 1)       # with "all", keep at least about half for training
    if d["source"] == "xlam":
        rows = load_xlam(d["xlam_id"], d.get("xlam_revision"))
        bfcl = load_bfcl(d["bfcl_id"], d["bfcl_revision"]) if d["bfcl"] else []
    elif d["source"] == "synthetic":
        print("[data] NOTE: synthetic data is for checking the plumbing only; do not report quality numbers from it")
        rows = load_synthetic(4000, d["seed"])
        bfcl = synthetic_bfcl() if d["bfcl"] else []
    else:
        raise ValueError(f"unknown data.source {d['source']}")
    n_raw = len(rows)
    random.Random(d["seed"]).shuffle(rows)
    unique = {}
    for ex in rows:
        unique.setdefault(norm_query(ex["query"]), ex)
    rows = list(unique.values())

    if len(rows) < 1.3 * need:
        scale = len(rows) / (1.3 * need)
        sizes = {k: max(1, int(v * scale)) for k, v in sizes.items()}
        print(f"[data] only {len(rows)} unique queries for {need} wanted; split sizes scaled down to {sizes}")

    if use_all:
        sizes["train"] = float("inf")
    held = _held_out_functions(rows, d["holdout_tool_frac"] if d["source"] == "xlam" else 0.0, d["seed"])

    def n_tok(text):
        return len(tok(text, add_special_tokens=False).input_ids)

    def fits(ex, labelled):
        if n_tok(render_fn(messages_for(ex))) > d["max_prompt_tokens"]:
            return False
        return not labelled or n_tok(serialize_calls(ex["answers"])[0]) <= d["max_answer_tokens"]

    unseen, seen, mixed = [], [], 0
    for ex in rows:
        gold = {a["name"] for a in ex["answers"]}
        if gold and gold <= held:
            unseen.append(ex)
        elif not held & (gold | {t["name"] for t in ex["tools"]}):
            seen.append(ex)
        else:
            mixed += 1                            # examples that mix held-out and normal functions are dropped

    out = {k: [] for k in SPLITS}
    out["bfcl"] = bfcl
    protected = [frozenset(norm_query(ex["query"]).split()) for ex in bfcl]      # + dev and test queries, below
    n_unseen = sizes["test"] // 2 if held else 0
    for ex in unseen:
        if len(out["test"]) >= n_unseen:
            break
        if fits(ex, True):
            out["test"].append({**ex, "slice": "unseen functions"})
            protected.append(frozenset(norm_query(ex["query"]).split()))
    dropped, too_long, order, k = 0, 0, ["test", "dev", "calib", "qad_pool", "train"], 0
    for ex in seen:
        while k < len(order) and len(out[order[k]]) >= sizes[order[k]]:
            k += 1
        if k == len(order):
            break
        name = order[k]
        words = frozenset(norm_query(ex["query"]).split())
        if name != "test" and _too_similar(words, protected, d["near_dup_jaccard"]):
            dropped += 1
            continue
        if not fits(ex, name not in UNLABELED):
            too_long += 1
            continue
        if name == "test":
            ex = {**ex, "slice": "seen functions"} if held else ex
        if name in ("test", "dev"):
            protected.append(words)
        out[name].append({**ex, "answers": []} if name in UNLABELED else ex)
    short = {n: (len(out[n]), sizes[n]) for n in SPLITS
             if len(out[n]) < (1 if sizes[n] == float("inf") else 0.9 * sizes[n])}
    if short:
        raise SystemExit(f"[data] not enough clean examples (got, wanted): {short}. Lower the data.n_* sizes.")
    random.Random(d["seed"] + 1).shuffle(out["test"])      # so the first n test examples are a fair sample
    info = {"raw_rows": n_raw, "unique_queries": len(rows), "near_duplicates_dropped": dropped,
            "held_out_functions": len(held), "held_out_rows": len(unseen) + mixed, "too_long": too_long,
            "bfcl_functions_also_in_train": len({t["name"] for ex in bfcl for t in ex["tools"]}
                                                & {t["name"] for ex in out["train"] for t in ex["tools"]}),
            "sizes": {n: len(v) for n, v in out.items()}}
    check_splits(out, d["near_dup_jaccard"])
    return out, info


def check_splits(splits, thresh):
    """Independent leakage check, run on every build. Raises if any rule above is broken."""
    splits = {"bfcl": [], **splits}
    keys = {k: {norm_query(ex["query"]) for ex in v} for k, v in splits.items()}
    words = {k: [frozenset(q.split()) for q in v] for k, v in keys.items()}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            if keys[a] & keys[b]:
                raise AssertionError(f"leak: {a} and {b} share queries")
    for k in SPLITS:
        for target in ("dev", "test", "bfcl"):
            if k not in ("test", target) and any(_too_similar(w, words[target], thresh) for w in words[k]):
                raise AssertionError(f"leak: {k} has near-duplicates of {target}")
    unseen = {a["name"] for ex in splits["test"] if ex.get("slice") == "unseen functions" for a in ex["answers"]}
    for k in SPLITS:
        if k != "test" and unseen & {t["name"] for ex in splits[k] for t in ex["tools"]}:
            raise AssertionError(f"leak: held-out functions appear in {k}")
    if any(ex["answers"] for k in UNLABELED for ex in splits[k]):
        raise AssertionError("leak: unlabeled splits still contain gold answers")


def save_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------------------------------------------------------------------------
# General text (WikiText-2), for general-ability KL / perplexity and the "generic" QAD source
# ---------------------------------------------------------------------------
_FALLBACK_TEXT = (
    "The history of computing spans mechanical calculators, vacuum tubes, transistors and integrated circuits. "
    "Modern accelerators multiply matrices in low precision to save memory and energy. "
    "Rivers carry sediment to the sea, building deltas over thousands of years. "
)


def get_wikitext(split="test", source="xlam"):
    if source == "synthetic":
        return _FALLBACK_TEXT * 400
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return "\n\n".join(t for t in ds["text"] if t.strip())


def text_chunks(tok, text, seq_len, n, seed=0, shuffle=False):
    ids = tok(text, add_special_tokens=False).input_ids
    chunks = [ids[i:i + seq_len] for i in range(0, len(ids) - seq_len + 1, seq_len)]
    if shuffle:
        random.Random(seed).shuffle(chunks)
    return chunks[:n]


# ---------------------------------------------------------------------------
# Long agent traces for the KV-cache test
# ---------------------------------------------------------------------------
TRACE_TOOLS = [
    {"name": "lookup_order", "description": "Look up an order by its id",
     "parameters": {"order_id": {"type": "str"}}},
    {"name": "cancel_shipment", "description": "Cancel a shipment using its tracking number",
     "parameters": {"tracking_number": {"type": "str"}}},
]
_WORDS = ("cable lamp kettle drill jacket notebook charger blender monitor tent pillow speaker "
          "backpack router camera scarf heater stapler").split()
_STATUS = ["processing", "packed", "in transit", "delayed", "out for delivery"]


def _rand(rng, alphabet, n):
    return "".join(rng.choice(alphabet) for _ in range(n))


def _lookup_turn(rng, order_id, tracking):
    result = {"order_id": order_id, "tracking_number": tracking, "status": rng.choice(_STATUS),
              "items": rng.sample(_WORDS, 3), "note": f"Handled by depot {_rand(rng, string.ascii_uppercase, 3)}."}
    call, _ = serialize_calls([{"name": "lookup_order", "arguments": {"order_id": order_id}}])
    return [{"role": "user", "content": f"Look up order {order_id}."},
            {"role": "assistant", "content": call},
            {"role": "user", "content": "Tool result: " + json.dumps(result)}]


def build_trace(rng, n_turns, needle_index):
    """A multi-turn agent trace with n_turns order lookups. The final request needs the tracking number
    returned at turn `needle_index`; every other turn returns a different (distractor) tracking number."""
    orders = []
    seen = set()
    while len(orders) < n_turns:
        oid = "ORD-" + _rand(rng, string.digits, 6)
        if oid in seen:
            continue
        seen.add(oid)
        orders.append((oid, "TRK-" + _rand(rng, string.ascii_uppercase + string.digits, 8)))
    msgs = [{"role": "system", "content": SYSTEM_TMPL.format(tools=json.dumps(TRACE_TOOLS))}]
    for oid, trk in orders:
        msgs += _lookup_turn(rng, oid, trk)
    n_oid, n_trk = orders[needle_index]
    msgs.append({"role": "user", "content": f"Cancel the shipment for order {n_oid}. "
                                            "Use the tracking number from its lookup result."})
    return {"messages": msgs, "needle": n_trk, "distractors": [t for _, t in orders if t != n_trk],
            "needle_order": n_oid}


def build_traces(tok, render_fn, lengths, per_length, seed=0):
    """Build traces close to each target token length, with the needle at early / middle / late depth."""
    rng = random.Random(seed)
    probe = build_trace(random.Random(1), 10, 0)
    per_turn = len(tok(render_fn(probe["messages"]), add_special_tokens=False).input_ids) / 10
    traces = []
    depths = [0.1, 0.5, 0.9]
    for L in lengths:
        n_turns = max(2, int(L / per_turn))
        for j in range(per_length):
            depth = depths[j % len(depths)]
            t = build_trace(rng, n_turns, int(depth * (n_turns - 1)))
            t.update({"target_len": L, "depth": depth})
            traces.append(t)
    return traces
