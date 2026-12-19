"""Stage 6: load testing and endpoint checks against any OpenAI-compatible server
(a local `vllm serve`, or a Parasail dedicated deployment).

- load_test: concurrency sweep, streaming; time to first token (TTFT), time per output token (TPOT),
  end-to-end latency (p50/p95/p99), throughput, and cost for a given GPU price. Every request starts with its own
  random id, so no server can answer from its prefix cache, and every level sends at least 8 x concurrency requests.
- endpoint_eval: tool-call accuracy through the endpoint in two modes:
    "completions" - we render the prompt with the chat template ourselves (exact control)
    "chat"        - the server applies its own chat template
  If the two disagree, the deployment's chat template / thinking setting differs from training.
"""
import asyncio
import json
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import uuid

import httpx

from quantguard.common import get_splits, prompts_for, run_key, source_ckpt, test_set
from quantguard.data import messages_for
from quantguard.modeling import load_tokenizer, render, turn_end
from quantguard.provenance import ckpt_id
from quantguard.scoring import score_toolcalls


def _pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


class Endpoint:
    def __init__(self, base_url, model, api_key=None, timeout=300):
        self.base = base_url.rstrip("/")
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.timeout = timeout
        self.stream_usage = True
        self.allow_ignore_eos = True

    async def stream_completion(self, client, prompt, max_tokens, ignore_eos=False, stop=None):
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": True}
        if self.stream_usage:
            body["stream_options"] = {"include_usage": True}
        if ignore_eos and self.allow_ignore_eos:
            body["ignore_eos"] = True
        if stop:
            body["stop"] = stop
        t0 = time.perf_counter()
        first = last = None
        gaps, chunks, usage, text = [], 0, None, []
        async with client.stream("POST", f"{self.base}/completions", json=body, headers=self.headers) as r:
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {(await r.aread())[:300]!r}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                obj = json.loads(payload)
                if obj.get("usage"):
                    usage = obj["usage"]
                ch = obj.get("choices") or []
                if ch and ch[0].get("text"):
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    else:
                        gaps.append(now - last)
                    last = now
                    chunks += 1
                    text.append(ch[0]["text"])
        end = time.perf_counter()
        out_tok = (usage or {}).get("completion_tokens") or chunks
        return {"ttft": (first or end) - t0, "e2e": end - t0, "gaps": gaps, "out_tokens": out_tok,
                "prompt_tokens": (usage or {}).get("prompt_tokens"), "text": "".join(text)}

    async def chat(self, client, messages, max_tokens, extra=None):
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}
        body.update(extra or {})
        r = await client.post(f"{self.base}/chat/completions", json=body, headers=self.headers)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        return r.json()["choices"][0]["message"].get("content") or ""

    async def completion(self, client, prompt, max_tokens, stop=None):
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0}
        if stop:
            body["stop"] = stop
        r = await client.post(f"{self.base}/completions", json=body, headers=self.headers)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        return r.json()["choices"][0]["text"]


async def _batched(ep, make_prompt, levels, requests_at_once, max_tokens, ignore_eos, deadline=None):
    """Throughput with many prompts on the GPU but few requests open: every request carries a list of prompts.

    For hosts that refuse more than a few requests at once. It measures what the GPU can do with that many sequences, not
    what that many separate users would experience, so there is no time to first token here.
    A host that does not support lists gives rows with errors, never an exception: the paid run goes on.
    """
    out = []
    limits = httpx.Limits(max_connections=requests_at_once + 4, max_keepalive_connections=requests_at_once + 4)
    async with httpx.AsyncClient(timeout=ep.timeout, limits=limits) as client:
        for total in levels:
            size = max(1, total // requests_at_once)
            n = 8 * requests_at_once
            sem, errors = asyncio.Semaphore(requests_at_once), []

            # rendered before the clock starts: this is our own work, not the server's
            batches = [[make_prompt(i * size + j) for j in range(size)] for i in range(n)]

            async def one(i):
                body = {"model": ep.model, "prompt": batches[i], "max_tokens": max_tokens, "temperature": 0}
                if ignore_eos and ep.allow_ignore_eos:
                    body["ignore_eos"] = True
                async with sem:
                    t0 = time.perf_counter()
                    try:
                        r = await client.post(f"{ep.base}/completions", json=body, headers=ep.headers)
                        if r.status_code != 200:
                            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
                        j = r.json()
                        if len(j["choices"]) != size:
                            raise RuntimeError(f"{size} prompts sent, {len(j['choices'])} answers returned")
                        u = j["usage"]
                        return time.perf_counter() - t0, u["completion_tokens"], u["prompt_tokens"]
                    except Exception as e:   # noqa: BLE001
                        errors.append(repr(e)[:200])
                        return None

            t0 = time.perf_counter()
            left = None if deadline is None else deadline - time.time()
            if left is not None and left <= 0:
                print(f"  stopping before {total} batched prompts: time budget reached")
                break
            try:
                rs = [r for r in await asyncio.wait_for(asyncio.gather(*(one(i) for i in range(n))), left) if r]
            except asyncio.TimeoutError:
                print(f"  {total} batched prompts: cut off by the time budget and not reported")
                break
            wall = time.perf_counter() - t0
            out_tok, in_tok = sum(r[1] for r in rs), sum(r[2] for r in rs)
            row = {"prompts_at_once": size * requests_at_once, "requests_at_once": requests_at_once,
                   "prompts_per_request": size, "prompts": size * len(rs), "errors": len(errors), "wall_s": wall,
                   "output_tok_per_s": out_tok / wall, "total_tok_per_s": (out_tok + in_tok) / wall,
                   "req_per_s": size * len(rs) / wall, "mean_out_tokens": out_tok / max(1, size * len(rs)),
                   "request_p50": _pct([r[0] for r in rs], 50), "request_p95": _pct([r[0] for r in rs], 95),
                   "error_samples": errors[:3]}
            out.append(row)
            print(f"  batched {row['prompts_at_once']:>3} prompts ({requests_at_once} requests x {size}): "
                  f"{row['output_tok_per_s']:8.1f} out tok/s | request p50 {row['request_p50'] or 0:.3f}s "
                  f"p95 {row['request_p95'] or 0:.3f}s | errors {len(errors)}", flush=True)
    return out


NOT_READY = ("HTTP 404", "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504")


async def _until_ready(ep, client, make_prompt, at_once, timeout=240, pause=5):
    """A host can report a deployment as online before its gateway lets requests through. Wait until `at_once` requests
    in parallel succeed twice in a row. Raises only if not even a single request works by the end."""
    t0, good, any_ok, last = time.time(), 0, False, None
    while True:
        rs = await asyncio.gather(*(ep.stream_completion(client, make_prompt(i), 4) for i in range(at_once)),
                                  return_exceptions=True)
        errors = [r for r in rs if isinstance(r, Exception)]
        for e in errors:
            if "HTTP 400" in str(e) or "HTTP 422" in str(e):
                return                                   # it answers, but dislikes a parameter: _warm_up sorts that out
            if not isinstance(e, httpx.HTTPError) and not any(s in str(e) for s in NOT_READY):
                raise e                                  # for example a wrong key: waiting would not help
        any_ok = any_ok or len(errors) < len(rs)
        good = 0 if errors else good + 1
        if good == 2:
            return
        if errors:
            last = errors[0]
            if time.time() - t0 > timeout:
                if any_ok:
                    print(f"  still refusing some of {at_once} parallel requests; going on", flush=True)
                    return
                raise last
            print(f"  endpoint not ready yet ({len(errors)} of {at_once} refused), trying again", flush=True)
            await asyncio.sleep(pause)


async def _warm_up(ep, client, prompt, ignore_eos):
    """Two uncounted requests. Also finds out which optional parameters the server accepts."""
    for flag in (None, "stream_usage", "allow_ignore_eos"):
        if flag:
            setattr(ep, flag, False)
        try:
            for _ in range(2):
                await ep.stream_completion(client, prompt, 16, ignore_eos)
            return
        except RuntimeError as e:
            if "HTTP 400" not in str(e) and "HTTP 422" not in str(e):
                raise
            last = e
    raise last


async def _sweep(ep, make_prompt, levels, n_per_level, max_tokens, ignore_eos, deadline=None):
    """deadline (time.time() value) is hard: requests still running at that moment are cancelled."""
    def left():
        return None if deadline is None else deadline - time.time()

    limits = httpx.Limits(max_connections=max(levels) + 8, max_keepalive_connections=max(levels) + 8)
    out = []
    async with httpx.AsyncClient(timeout=ep.timeout, limits=limits) as client:
        if deadline is not None and left() <= 0:
            return out
        await asyncio.wait_for(_until_ready(ep, client, make_prompt, min(8, max(levels))), left())
        await asyncio.wait_for(_warm_up(ep, client, make_prompt(0), ignore_eos), left())
        for c in levels:
            if deadline is not None and left() <= 0:
                print(f"  stopping sweep before concurrency {c}: time budget reached")
                break
            sem = asyncio.Semaphore(c)
            n = max(n_per_level, 8 * c)
            errors = []

            async def one(i):
                async with sem:
                    try:
                        return await ep.stream_completion(client, make_prompt(i), max_tokens, ignore_eos)
                    except Exception as e:   # noqa: BLE001
                        errors.append(repr(e)[:200])
                        return None

            t0 = time.perf_counter()
            try:
                rs = [r for r in await asyncio.wait_for(asyncio.gather(*(one(i) for i in range(n))), left()) if r]
            except asyncio.TimeoutError:
                print(f"  concurrency {c} was cut off by the time budget and is not reported")
                break
            wall = time.perf_counter() - t0
            out_tok = sum(r["out_tokens"] for r in rs)
            in_tok = sum(r["prompt_tokens"] or 0 for r in rs)
            tpot = [(r["e2e"] - r["ttft"]) / (r["out_tokens"] - 1) for r in rs if r["out_tokens"] > 1]
            ttft, e2e = [r["ttft"] for r in rs], [r["e2e"] for r in rs]
            row = {"concurrency": c, "requests": len(rs), "errors": len(errors), "wall_s": wall,
                   "output_tok_per_s": out_tok / wall, "total_tok_per_s": (out_tok + in_tok) / wall,
                   "req_per_s": len(rs) / wall, "error_samples": errors[:3],
                   "mean_out_tokens": statistics.mean([r["out_tokens"] for r in rs]) if rs else 0}
            for name, xs in (("ttft", ttft), ("tpot", tpot), ("e2e", e2e)):
                row.update({f"{name}_p{p}": _pct(xs, p) for p in (50, 95, 99)})
            out.append(row)
            print(f"  c={c:>3}: {row['output_tok_per_s']:8.1f} out tok/s | TTFT p50 {row['ttft_p50'] or 0:.3f}s "
                  f"p95 {row['ttft_p95'] or 0:.3f}s | TPOT p50 {1000 * (row['tpot_p50'] or 0):.1f}ms "
                  f"p95 {1000 * (row['tpot_p95'] or 0):.1f}ms | errors {len(errors)}", flush=True)
    return out


def add_costs(rows, price_per_hour):
    for r in rows:
        if price_per_hour and r["output_tok_per_s"] > 0:
            r["usd_per_1m_output_tokens"] = price_per_hour / (r["output_tok_per_s"] * 3600) * 1e6
            r["usd_per_1m_total_tokens"] = price_per_hour / (r["total_tok_per_s"] * 3600) * 1e6
            r["usd_per_1k_requests"] = price_per_hour / (r["req_per_s"] * 3600) * 1e3
    return rows


def load_test(cfg, endpoint, label, price_per_hour=None, levels=None, n_per_level=None, deadline=None, info=None,
              batched=None, batched_requests=8):
    b = cfg["bench"]
    splits = get_splits(cfg)
    src = source_ckpt(cfg)
    tok = load_tokenizer(src)
    test = test_set(cfg, splits)

    def make_prompt(i):
        msgs = messages_for(test[i % len(test)])
        msgs[0] = {**msgs[0], "content": f"Request id {uuid.uuid4().hex}.\n{msgs[0]['content']}"}
        return render(tok, msgs)

    rows = asyncio.run(_sweep(endpoint, make_prompt, levels or b["concurrency"],
                              n_per_level or b["requests_per_level"], b["max_tokens"], b["ignore_eos"], deadline))
    more = asyncio.run(_batched(endpoint, make_prompt, batched or [], batched_requests, b["max_tokens"], b["ignore_eos"],
                                deadline))
    res = {"label": label, "endpoint": endpoint.base, "model": endpoint.model, "gpu_price_per_hour": price_per_hour,
           "max_tokens": b["max_tokens"], "ignore_eos": b["ignore_eos"] and endpoint.allow_ignore_eos,
           "prefix_cache": "defeated with a random id at the start of every prompt", "key": run_key(cfg, src),
           "sweep": add_costs(rows, price_per_hour), "batched": add_costs(more, price_per_hour), **(info or {})}
    cfg.save_result(f"bench_{label}", res)
    return res


def endpoint_eval(cfg, endpoint, label, n=None, concurrency=16, chat_extra=None, deadline=None, info=None):
    """Tool-call accuracy through the endpoint, with our template (completions) and the server's (chat)."""
    splits = get_splits(cfg)
    src = source_ckpt(cfg)
    tok = load_tokenizer(src)
    test = test_set(cfg, splits)[: n or None]
    prompts = prompts_for(tok, test)
    stop = [turn_end(tok)]
    max_tok = cfg["eval"]["max_new_tokens"]
    extra = chat_extra if chat_extra is not None else {"chat_template_kwargs": {"enable_thinking": False}}

    async def go():
        sem = asyncio.Semaphore(concurrency)
        async with httpx.AsyncClient(timeout=endpoint.timeout) as client:
            async def comp(p):
                async with sem:
                    try:
                        return await endpoint.completion(client, p, max_tok, stop)
                    except Exception as e:   # noqa: BLE001
                        return f"__error__ {e!r}"

            async def chat(ex):
                async with sem:
                    try:
                        return await endpoint.chat(client, messages_for(ex), max_tok, extra)
                    except Exception as e:   # noqa: BLE001
                        return f"__error__ {e!r}"
            a = await asyncio.gather(*(comp(p) for p in prompts))
            b = await asyncio.gather(*(chat(ex) for ex in test))
            return a, b

    async def bounded():
        return await asyncio.wait_for(go(), None if deadline is None else max(1.0, deadline - time.time()))

    comp_out, chat_out = asyncio.run(bounded())
    # two failed requests are not "the same answer": the rate uses pairs where both requests succeeded
    pairs = [(a, b) for a, b in zip(comp_out, chat_out) if not (a.startswith("__error__") or b.startswith("__error__"))]
    res = {"label": label, "n": len(test),
           "completions_mode": score_toolcalls(comp_out, test), "chat_mode": score_toolcalls(chat_out, test),
           "chat_extra": extra,
           "same_output_rate": sum(a.strip() == b.strip() for a, b in pairs) / len(pairs) if pairs else 0.0,
           "answered_pairs": len(pairs), "key": run_key(cfg, src), **(info or {}),
           "errors": sum(x.startswith("__error__") for x in comp_out + chat_out),
           "samples": {"completions": comp_out[:3], "chat": chat_out[:3]}}
    cm, ch = res["completions_mode"], res["chat_mode"]
    print(f"[{label}] completions exact={cm['exact_acc']:.3f} | chat exact={ch['exact_acc']:.3f} | "
          f"identical outputs {res['same_output_rate']:.1%} | errors {res['errors']}")
    if abs(cm["exact_acc"] - ch["exact_acc"]) > 0.05 or res["same_output_rate"] < 0.9:
        print("  WARNING: chat mode differs from our template. Check the served chat template and the thinking flag.")
    if res["errors"]:
        print(f"  WARNING: {res['errors']} requests failed; they count as wrong answers in the accuracy above.")
    cfg.save_result(f"endpoint_{label}", res)
    return res


# ---------------------------------------------------------------------------
# Local vLLM server
# ---------------------------------------------------------------------------
class LocalServer:
    """`vllm serve` for one checkpoint. Always stopped again, also when it fails to start or is interrupted."""

    def __init__(self, cfg, ckpt, kv_cache_dtype="auto", extra_args=None):
        b = cfg["bench"]
        self.port = b["port"]
        self.name = f"qg-{os.path.basename(str(ckpt))}-{ckpt_id(ckpt)[:8]}"      # unique: the wrong server can't answer
        self.log_path = cfg.path("logs", f"vllm_serve_{os.path.basename(str(ckpt))}_{kv_cache_dtype}.log")
        exe = None if os.environ.get("QG_VLLM_AS_MODULE") else shutil.which("vllm")     # the smoke test sets this
        base = [exe, "serve", str(ckpt)] if exe else [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
                                                     "--model", str(ckpt)]
        self.cmd = base + ["--port", str(self.port), "--served-model-name", self.name,
                           "--max-model-len", str(b["max_model_len"]), "--gpu-memory-utilization", str(b["gpu_mem"]),
                           "--kv-cache-dtype", kv_cache_dtype] + list(extra_args or [])
        self.proc = self.log = None

    def __enter__(self):
        with socket.socket() as sk:
            sk.settimeout(2)
            if sk.connect_ex(("127.0.0.1", self.port)) == 0:
                raise RuntimeError(f"port {self.port} is already in use. Stop that server first (or --set bench.port=N)")
        print("[serve] " + " ".join(self.cmd), flush=True)
        try:
            self.log = open(self.log_path, "w")
            self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
            return self._wait_ready()
        except BaseException:
            self.stop()                # __exit__ does not run when __enter__ fails
            raise

    def _wait_ready(self, timeout=1200):
        url, t0 = f"http://127.0.0.1:{self.port}/v1", time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                tail = "\n".join(self.log_path.read_text(errors="replace").splitlines()[-30:])
                raise RuntimeError(f"vllm serve exited early. Last lines of {self.log_path}:\n{tail}")
            try:
                r = httpx.get(f"{url}/models", timeout=2)
                if r.status_code == 200:
                    ids = [m.get("id") for m in r.json().get("data", [])]
                    if self.name not in ids:
                        raise RuntimeError(f"port {self.port} serves {ids}, expected {self.name}")
                    print("[serve] ready", flush=True)
                    return Endpoint(url, self.name)
            except httpx.HTTPError:
                pass
            time.sleep(1)
        raise TimeoutError(f"vllm serve did not come up, see {self.log_path}")

    def stop(self):
        if self.proc:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(self.proc.pid, sig)
                except (ProcessLookupError, PermissionError):
                    pass
                try:
                    self.proc.wait(60)
                    if sig == signal.SIGTERM:
                        time.sleep(3)          # let child processes leave cleanly, then kill what is left
                except subprocess.TimeoutExpired:
                    pass
        if self.log:
            self.log.close()

    def __exit__(self, *exc):
        self.stop()
