"""Parasail: push checkpoints, deploy them on dedicated GPUs, test them, and stop them - inside a fixed budget.

Protection against overspending, from the outside in:
  1. `run` refuses to start unless the same checkpoint already passed every local test (preflight);
  2. the ledger (budget.py) reserves the worst-case cost before anything is created, and refuses above the cap;
  3. Parasail's own TIMER pauses the deployment a few minutes after the tests should be done;
  4. every wait and test has a hard deadline, and the deployment is stopped in a `finally` block until it is
     confirmed OFFLINE;
  5. a separate watchdog process stops it if this program dies.
Only `run` can start billing. There is deliberately no `resume` command.
"""
import asyncio
import json
import os
import random
import re
import signal
import subprocess
import sys
import time

import httpx

from quantguard import data as D
from quantguard.budget import Ledger
from quantguard.parasail_api import ApiError, Control, api_key, check_extra

STOP_MINUTES = 10


def control(cfg):
    return Control(cfg["parasail"]["control_base"])


def ledger(cfg):
    p = cfg["parasail"]
    return Ledger(cfg.root / "parasail_ledger.json", p["max_total_dollars"], p["balance_floor_dollars"],
                  p["billing_round_minutes"])


def hf_read_token():
    """The token Parasail uses to download a private repo. Never the main HF_TOKEN: that one can write."""
    t = os.environ.get("HF_READ_TOKEN")
    if not t:
        print("[parasail] HF_READ_TOKEN is not set, so only public repos will work. Create a fine-grained, read-only "
              "token for the repos you deploy.")
    elif t == os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_READ_TOKEN is the same as HF_TOKEN. Parasail should get a separate read-only token.")
    return t


def redact(obj):
    """Remove secrets and personal details before a reply is printed or saved."""
    secrets = [v for k in ("HF_TOKEN", "HF_READ_TOKEN", "PARASAIL_API_KEY") if (v := os.environ.get(k))]
    if isinstance(obj, dict):
        return {k: "<redacted>" if re.search(r"key|token|secret|email|creator|account", str(k), re.I) and v is not None else redact(v)
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(v) for v in obj]
    if isinstance(obj, str):
        for sec in secrets:
            obj = obj.replace(sec, "<redacted>")
    return obj


PUBLIC_FIELDS = ("id", "deploymentName", "modelName", "engine", "replicas", "scaleDownPolicy", "scaleDownThreshold",
                 "contextLength", "createdAt")


def public_deployment(d, extra=()):
    """The part of a deployment reply that goes into the results, which are meant to be published. The full reply holds
    the owner's name, email and account."""
    return {k: d[k] for k in (*PUBLIC_FIELDS, *extra) if k in d}


def _device_list(resp):
    return resp if isinstance(resp, list) else resp.get("devices") or resp.get("deviceConfigs") or resp.get("data") or []


def print_devices(devs):
    print(f"  {'#':>2} {'device':<28} {'count':>5} {'$/hour':>10} {'available':>9} {'recommended':>11}")
    for i, d in enumerate(devs):
        print(f"  {i:>2} {str(d.get('displayName') or d.get('device')):<28} {str(d.get('count')):>5} "
              f"{str(d.get('cost')):>10} {str(d.get('available')):>9} {str(d.get('recommended')):>11}")


def hourly_price(dev):
    """`cost` is documented as the hourly cost of the full hardware configuration."""
    try:
        return float(dev.get("cost"))
    except (TypeError, ValueError):
        return None


def choose_device(devs, match):
    """The cheapest available SINGLE-GPU option whose name contains `match`."""
    ok = [d for d in devs if match.lower() in f"{d.get('displayName', '')} {d.get('device', '')}".lower()
          and d.get("available", True) and (d.get("count") or 1) == 1 and hourly_price(d)]
    if not ok:
        raise SystemExit(f"no available single-GPU device with a known price matches '{match}'")
    return {**min(ok, key=hourly_price), "selected": True}


def weight_bytes(path):
    return sum(f.stat().st_size for f in path.glob("*.safetensors"))


def preflight(cfg, model, ckpt):
    """Everything that can be checked for free, checked before paying. Returns a list of problems."""
    from quantguard.common import check_derived, get_splits, run_key, source_ckpt
    from quantguard.provenance import ckpt_id
    get_splits(cfg)
    src = source_ckpt(cfg)
    path = cfg.ckpt(ckpt)
    if not (path / "config.json").exists():
        return [f"local checkpoint {ckpt} does not exist"]
    if not weight_bytes(path):
        return [f"{path} has no weights (*.safetensors): did Google Drive finish saving it?"]
    problems, key, cid = [], run_key(cfg, src), ckpt_id(path)
    if check_derived(cfg, ckpt, src):
        problems.append(f"{ckpt} {check_derived(cfg, ckpt, src)}")
    push = cfg.load_result(f"push_{ckpt}") or {}
    if push.get("repo_id") != model or push.get("ckpt_id") != cid:
        problems.append(f"{model} is not the current {ckpt}: run `parasail push --ckpt {ckpt} --model {model}`")
    real = cfg.load_result(f"real_{ckpt}") or {}
    if "toolcall" not in real or real.get("key") != key or real.get("ckpt_id") != cid:
        problems.append(f"no successful `realcheck --checkpoints {ckpt}` for this exact checkpoint")
    results = [json.loads(p.read_text()) for p in (cfg.root / "results").glob("*.json")]
    mine = [r for r in results if isinstance(r, dict) and r.get("ckpt_id") == cid and r.get("key") == key]
    if not any(r.get("sweep") and not any(x["errors"] for x in r["sweep"]) for r in mine):
        problems.append(f"no error-free local load test: run `bench --ckpt {ckpt} --with-eval`")
    need = cfg["parasail"]["min_same_output_rate"]
    if not any(r.get("errors") == 0 and r.get("same_output_rate", 0) >= need for r in mine if "chat_mode" in r):
        problems.append(f"no clean local endpoint check with identical outputs >= {need:.0%}: "
                        f"run `bench --ckpt {ckpt} --with-eval`")
    return problems


def _start_watchdog(cfg, dep_id, deadline, label):
    logs = cfg.path("logs", f"watchdog_{label}.log")
    done = cfg.path("logs", f"watchdog_{label}_{dep_id}.done")
    done.unlink(missing_ok=True)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "PYTHONPATH": root + os.pathsep + os.environ.get("PYTHONPATH", "")}
    with open(logs, "w") as fh:
        subprocess.Popen([sys.executable, "-m", "quantguard.watchdog", "--base", cfg["parasail"]["control_base"],
                          "--id", str(dep_id), "--deadline", str(deadline), "--parent", str(os.getpid()),
                          "--done-file", str(done)], stdout=fh, stderr=subprocess.STDOUT, env=env,
                         start_new_session=True)
    return done


def deploy_and_test(cfg, model, ckpt, device_match, label, yes=False, dry_run=False):
    """Free checks -> reserve the worst-case cost -> deploy -> test -> stop, confirmed."""
    from quantguard.bench import Endpoint, endpoint_eval, load_test
    p = cfg["parasail"]
    ctl, led, token = control(cfg), ledger(cfg), hf_read_token()
    extra = dict(p["create_extra"] or {})
    check_extra(extra)                                  # before anything is reserved
    minutes = p["startup_minutes"] + p["test_minutes"] + STOP_MINUTES
    name = re.sub(r"[^a-z0-9-]+", "-", f"qg-{label}".lower()).strip("-")[:40].strip("-")

    problems = preflight(cfg, model, ckpt)
    if problems:
        raise SystemExit("[parasail] not deploying, nothing was spent:\n  - " + "\n  - ".join(problems))
    sup = ctl.support(model, token)
    if sup.get("supported") is not True:
        raise SystemExit(f"[parasail] support check did not say yes, nothing was spent: {redact(sup)}")
    devs = _device_list(ctl.devices(model, token))
    print_devices(devs)
    dev = choose_device(devs, device_match)
    price = hourly_price(dev)
    worst = led.check(label, price, minutes, p["max_dollars"])
    print(led.summary())
    print(f"[parasail] {model} on {dev.get('displayName') or dev.get('device')} at ${price:.2f}/h, at most {minutes} "
          f"min: worst case ${worst:.2f}, leaving ${led.available() - worst:.2f}")
    if dry_run:
        print("[parasail] dry run: every check passed, nothing was created")
        return None
    if not yes and input("Create the deployment and start billing? [y/N] ").strip().lower() != "y":
        raise SystemExit("cancelled, nothing was spent")

    def on_term(*_):
        raise KeyboardInterrupt("terminated")           # so that the `finally` below also runs on SIGTERM / SIGHUP
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, on_term)

    led.reserve(label, price, minutes, p["max_dollars"])
    t_start = time.time()
    record = {"device": dev, "label": label, "model": model, "ckpt": ckpt, "price_per_hour": price}
    dep_id = done = None
    try:
        try:
            created = ctl.create(name, model, dev, p["test_minutes"] + 2, token, extra=extra)
        except ApiError as e:
            if 400 <= e.status < 500 and e.status not in (408, 409, 429):
                led.release(label)                      # refused: there is no deployment and no bill
            raise
        dep_id = created.get("id")
        if dep_id is None:
            raise RuntimeError(f"create returned no id: {redact(created)}")
        led.set_id(label, dep_id)
        done = _start_watchdog(cfg, dep_id, t_start + (p["startup_minutes"] + p["test_minutes"] + 2) * 60, label)
        print(f"[parasail] created deployment {dep_id} ({name})")
        record["deployment"] = public_deployment(created, extra)
        for k, v in extra.items():
            if created.get(k) != v:
                print(f"[parasail] WARNING: asked for {k}={v!r}, Parasail's reply says {created.get(k)!r}")
        d = ctl.wait_online(dep_id, p["startup_minutes"] * 60, p["poll_seconds"])
        record["online_after_s"] = time.time() - t_start
        alias = d.get("externalAlias") or created.get("externalAlias")
        if not alias:
            raise RuntimeError("no externalAlias in the reply, so the endpoint can't be called")
        ep = Endpoint(p["api_base"], alias, api_key(), timeout=120)
        deadline = time.time() + p["test_minutes"] * 60
        # the load test first: it is the number that can't be measured locally
        record["bench"] = load_test(cfg, ep, f"parasail_{label}", price, p["bench_concurrency"],
                                    p["bench_requests_per_level"], deadline, info={"ckpt": ckpt, "model": name},
                                    batched=p["batched_prompts"], batched_requests=p["batched_requests"])
        record["endpoint_eval"] = endpoint_eval(cfg, ep, f"parasail_{label}", n=p["eval_n"], deadline=deadline,
                                                concurrency=p["eval_concurrency"], info={"ckpt": ckpt})
    except BaseException as e:
        record["error"] = redact(f"{type(e).__name__}: {e}")
        raise
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)          # a second Ctrl-C must not interrupt the stop itself
        if dep_id is not None:
            print("[parasail] stopping the deployment ...", flush=True)
            record["stop_confirmed"] = ctl.stop_confirmed(dep_id, timeout=STOP_MINUTES * 60, poll=min(5, p["poll_seconds"]))
            if record["stop_confirmed"]:
                led.close(label=label)
                done and done.write_text("ok")
                print(f"[parasail] deployment {dep_id} is OFFLINE: billing stopped")
            else:
                print(f"!!! COULD NOT CONFIRM that deployment {dep_id} stopped. Open the Parasail dashboard and pause it "
                      "NOW. The watchdog keeps trying, and no new run is allowed until this is resolved.", flush=True)
        elif "error" in record and any(e["state"] == "open" for e in led._load()["entries"]):
            print("!!! Parasail's reply to the create request was unclear, so a deployment MAY exist. Check the "
                  f"dashboard for '{name}' NOW. No new run is allowed until you do (`parasail budget --resolve`).")
        record["minutes_from_create_to_stop"] = (time.time() - t_start) / 60
        record["cost_if_billed_by_minute"] = price * record["minutes_from_create_to_stop"] / 60
        record["cost_worst_case"] = led.cost(price, record["minutes_from_create_to_stop"])
        cfg.save_result(f"parasail_{label}", record)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_DFL)
        print(led.summary())
    return record


def stop_by_hand(cfg, dep_id):
    """`parasail pause --id`: stop a deployment and settle its ledger entry."""
    if not control(cfg).stop_confirmed(dep_id, gone_ok=True):
        raise SystemExit(f"could not confirm that {dep_id} stopped: use the Parasail dashboard")
    led = ledger(cfg)
    if led.path.exists():
        led.close(dep_id=dep_id)
        print(led.summary())
    print(f"[parasail] {dep_id} is stopped")


# ---------------------------------------------------------------------------
# Generate unlabeled domain prompts with a cheap serverless model (QAD source "parasail")
# ---------------------------------------------------------------------------
GEN_INSTR = ("Here are the tools an assistant can call:\n{tools}\n\nWrite ONE realistic, specific request a user "
             "might send that needs one or more of these tools. Use concrete values (names, numbers, places). "
             "Output only the request text, nothing else.")


def gen_prompts(cfg, n=None):
    from quantguard.common import get_splits
    p = cfg["parasail"]
    n = n or p["n_generated_prompts"]
    splits = get_splits(cfg)
    pool = splits["qad_pool"]
    rng = random.Random(7)
    tool_sets = [rng.choice(pool)["tools"] for _ in range(n)]
    key = api_key()
    price = p["prompt_price_per_m"]
    # upper bound: at most one token per 2 characters in, 120 tokens out, and 3 attempts per prompt
    chars = sum(len(GEN_INSTR) + len(json.dumps(t)) for t in tool_sets)
    ledger(cfg).add_fixed("gen-prompts", 3 * (chars / 2 * price["input"] + n * 120 * price["output"]) / 1e6)
    usage = {"prompt_tokens": 0, "completion_tokens": 0}

    async def go():
        sem = asyncio.Semaphore(p["gen_concurrency"])
        async with httpx.AsyncClient(timeout=120) as client:
            async def one(i, tools):
                body = {"model": p["prompt_model"], "temperature": 0.9, "max_tokens": 120,
                        "messages": [{"role": "user", "content": GEN_INSTR.format(tools=json.dumps(tools))}]}
                async with sem:
                    for attempt in range(3):
                        try:
                            r = await client.post(p["api_base"].rstrip("/") + "/chat/completions", json=body,
                                                  headers={"Authorization": f"Bearer {key}"})
                            r.raise_for_status()
                            j = r.json()
                            u = j.get("usage") or {}
                            usage["prompt_tokens"] += u.get("prompt_tokens", 0)
                            usage["completion_tokens"] += u.get("completion_tokens", 0)
                            q = (j["choices"][0]["message"]["content"] or "").strip().strip('"')
                            return {"id": f"ps-{i}", "query": q, "tools": tools, "answers": []} if q else None
                        except Exception as e:   # noqa: BLE001
                            if attempt == 2:
                                print(f"  request {i} failed: {e!r}"[:200])
                            await asyncio.sleep(2 ** attempt)
            return await asyncio.gather(*(one(i, t) for i, t in enumerate(tool_sets)))

    rows = [r for r in asyncio.run(go()) if r]
    # generated text must not repeat or closely resemble a dev / test query either
    protected = [frozenset(D.norm_query(ex["query"]).split()) for k in ("dev", "test") for ex in splits[k]]
    n_all = len(rows)
    rows = [r for r in rows if not D._too_similar(frozenset(D.norm_query(r["query"]).split()), protected,
                                                  cfg["data"]["near_dup_jaccard"])]
    print(f"[parasail] dropped {n_all - len(rows)} generated prompts that resemble dev / test queries")
    path = cfg.path("data", "parasail_prompts.jsonl")
    D.save_jsonl(path, rows)
    cost = usage["prompt_tokens"] / 1e6 * price["input"] + usage["completion_tokens"] / 1e6 * price["output"]
    print(f"[parasail] {len(rows)} prompts -> {path} | tokens in/out {usage['prompt_tokens']}/"
          f"{usage['completion_tokens']} | approx cost ${cost:.4f}")
    cfg.save_result("parasail_gen_prompts", {"n": len(rows), "usage": usage, "approx_cost_usd": cost,
                                             "model": p["prompt_model"], "examples": [r["query"] for r in rows[:5]]})


def push_to_hf(cfg, ckpt, repo_id):
    from huggingface_hub import HfApi

    from quantguard.common import check_derived, source_ckpt
    from quantguard.provenance import ckpt_id
    problem = check_derived(cfg, ckpt, source_ckpt(cfg))
    if problem:
        raise SystemExit(f"{ckpt} {problem}")
    size = weight_bytes(cfg.ckpt(ckpt))
    if not size:
        raise SystemExit(f"{cfg.ckpt(ckpt)} has no weights (*.safetensors): did Google Drive finish saving it? Not uploaded.")
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id, private=True, exist_ok=True)
    if not api.repo_info(repo_id).private:
        raise SystemExit(f"{repo_id} already exists and is PUBLIC; use another name")
    # delete_patterns: files of an earlier checkpoint must not stay behind and get mixed in
    info = api.upload_folder(folder_path=str(cfg.ckpt(ckpt)), repo_id=repo_id, delete_patterns="*")
    online = sum(s.size or 0 for s in api.model_info(repo_id, files_metadata=True).siblings
                 if s.rfilename.endswith(".safetensors"))
    if online != size:
        raise SystemExit(f"{repo_id} holds {online} bytes of weights, expected {size}: push it again")
    cfg.save_result(f"push_{ckpt}", {"repo_id": repo_id, "ckpt_id": ckpt_id(cfg.ckpt(ckpt)),
                                     "commit": getattr(info, "oid", None)})
    print(f"[hf] uploaded {ckpt} -> https://huggingface.co/{repo_id} (private, {size / 1e9:.2f} GB of weights)")
