"""Tests for the rules that matter most: no leakage, correct statistics, and never spending too much.
No GPU, no downloads, no money. Run from the project root:  python -m pytest -q tests/test_logic.py"""
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantguard import budget, data as D, parasail as P, scoring as S  # noqa: E402
from quantguard.config import load_config  # noqa: E402
from quantguard.parasail_api import Control  # noqa: E402

PORT = 8799
URL = f"http://127.0.0.1:{PORT}"


# ---- scoring and statistics -------------------------------------------------------------------------
def test_agreement_is_one_for_identical_rows_and_refuses_wrong_shapes():
    rows = [[c + i for i in range(511)] for c in range(16)]
    assert S.agreement(rows, rows) == 1.0
    with pytest.raises(ValueError):
        S.agreement(rows, [rows])               # the old bug: silently scored 0%


def test_scoring_survives_malformed_calls():
    gold = [{"name": "f", "arguments": {"x": 1}}]
    for bad in ('[{"name": {"a": 1}}]', '[{"name": null}]', "", "hello", '[{"name": "f", "arguments": ', "[[[["):
        assert S.score_one(bad, gold)["exact"] == 0
    assert S.score_one('[{"name": "f", "arguments": {"x": 1.0}}]', gold)["exact"] == 1


def test_statistics():
    lo, hi = S.wilson(0.8, 400)
    assert 0.757 < lo < 0.760 and 0.835 < hi < 0.838
    t = S.paired([1] * 10 + [0] * 10, [0] * 10 + [0] * 10)
    assert t["lost"] == 10 and t["diff"] == -0.5 and abs(t["p"] - 2 / 2 ** 10) < 1e-12
    same = S.paired([1, 0] * 50, [1, 0] * 50)
    assert same["p"] == 1.0 and same["ci"][0] < -0.01 and same["ci"][1] > 0.01     # no change seen is not certainty
    assert S.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


# ---- splits -----------------------------------------------------------------------------------------
class Tok:
    def __call__(self, text, **kw):
        return type("E", (), {"input_ids": text.split()})()


def _fake_xlam(*_):
    words = [f"w{chr(97 + i)}{chr(97 + j)}" for i in range(26) for j in range(26)]
    rng, rows = random.Random(3), []
    for i in range(6000):
        name = f"fn_{i % 200}"
        w = rng.sample(words, 6)
        tools = [{"name": name, "parameters": {}}, {"name": f"fn_{(i * 7) % 200}", "parameters": {}}]
        rows.append({"id": f"x{i}", "query": " ".join(w), "tools": tools,
                     "answers": [{"name": name, "arguments": {"a": i}}]})
        if i % 5 == 0:
            rows.append({**rows[-1], "id": f"dup{i}", "query": " ".join(w).upper() + "!"})
    return rows


@pytest.fixture(autouse=True)
def _no_download(monkeypatch):
    monkeypatch.setattr(D, "load_bfcl", lambda *a: D.synthetic_bfcl())


def _split_cfg():
    c = load_config(None)
    c["data"].update(n_train=1000, n_calib=50, n_qad_pool=200, n_dev=100, n_test=200)
    return c


def test_splits_do_not_leak(monkeypatch):
    monkeypatch.setattr(D, "load_xlam", _fake_xlam)
    splits, info = D.build_splits(_split_cfg(), Tok(), lambda m: m[1]["content"])
    assert {k: len(v) for k, v in splits.items()} == {"train": 1000, "calib": 50, "qad_pool": 200, "dev": 100, "test": 200,
                                                       "bfcl": 6}
    assert info["held_out_functions"] > 0
    unseen = [ex for ex in splits["test"] if ex["slice"] == "unseen functions"]
    assert len(unseen) == 100
    held = {a["name"] for ex in unseen for a in ex["answers"]}
    for k in ("train", "calib", "qad_pool", "dev"):
        assert not held & {t["name"] for ex in splits[k] for t in ex["tools"]}
    assert all(ex["answers"] == [] for k in D.UNLABELED for ex in splits[k])
    D.check_splits(splits, 0.8)


def test_leak_checker_catches_planted_leaks(monkeypatch):
    monkeypatch.setattr(D, "load_xlam", _fake_xlam)
    splits, _ = D.build_splits(_split_cfg(), Tok(), lambda m: m[1]["content"])
    q = next(ex for ex in splits["test"] if ex["slice"] == "unseen functions")
    train = splits["train"]
    for bad in (q, {**train[0], "query": q["query"] + " please"}, {**train[0], "tools": q["tools"]}):
        with pytest.raises(AssertionError):                # same query, near-duplicate query, held-out function
            D.check_splits({**splits, "train": train + [bad]}, 0.8)
    with pytest.raises(AssertionError):
        D.check_splits({**splits, "calib": [{**splits["calib"][0], "answers": [{"name": "f"}]}]}, 0.8)


def test_training_on_everything_still_protects_the_tests(monkeypatch):
    monkeypatch.setattr(D, "load_xlam", _fake_xlam)
    near = dict(_fake_xlam()[7])                                  # a BFCL question that resembles a training row
    bf = {"id": "b", "query": near["query"] + " please", "tools": [], "answers": [], "accept": [], "slice": "simple"}
    monkeypatch.setattr(D, "load_bfcl", lambda *a: [bf])
    c = _split_cfg()
    c["data"]["n_train"] = "all"
    splits, info = D.build_splits(c, Tok(), lambda m: m[1]["content"])
    assert len(splits["train"]) > 3500 and len(splits["test"]) == 200
    assert not any(ex["query"] == near["query"] for k in ("train", "calib", "qad_pool", "dev") for ex in splits[k])
    with pytest.raises(AssertionError):
        D.check_splits({**splits, "train": splits["train"] + [near]}, 0.8)


def test_bfcl_scoring():
    gold = [{"f.x": {"a": [1], "unit": ["m", ""], "o": [{"k": ["New York"], "z": ["", 2]}]}}, {"f.x": {"a": [2], "unit": ["", "m"],
                                                                                                    "o": [""]}}]
    call = lambda **kw: {"name": "f.x", "arguments": kw}          # noqa: E731
    ok = [call(a=2), call(a=1, o={"k": "new-york"})]              # any order, optional left out, loose strings
    score = lambda calls: S.score_bfcl(json.dumps(calls), gold)["exact"]          # noqa: E731
    assert score(ok) == 1
    for bad in ([ok[0]], ok + [ok[0]], [ok[0], ok[0]], [ok[0], call(a=1)], [ok[0], call(a=1, o={"k": "new york"}, extra=1)],
                [ok[0], call(a=True, o={"k": "new york"})], [ok[0], call(a="1", o={"k": "new york"})]):
        assert score(bad) == 0
    assert S.score_bfcl("no json", gold) == {"valid": 0, "names": 0, "exact": 0}


# ---- config -----------------------------------------------------------------------------------------
def test_config_overrides(monkeypatch):
    monkeypatch.setenv("QG_RUN_DIR", "/from/env")
    assert load_config(None)["run_dir"] == "/from/env"
    c = load_config(None, ["run_dir=/from/cli", "repair.lr=1e-5"])
    assert c["run_dir"] == "/from/cli" and c["repair"]["lr"] == 1e-5
    with pytest.raises(SystemExit):
        load_config(None, ["repiar.steps=1"])


# ---- budget ----------------------------------------------------------------------------------------
def _ledger(tmp_path, balance=15.0, **kw):
    led = budget.Ledger(tmp_path / "l.json", **kw)
    led.init(balance)
    return led


def test_budget_rules(tmp_path):
    led = _ledger(tmp_path, max_total=1000)                       # a config typo can't raise the cap
    assert led.max_total == 15.0 and led.cap() == 9.5             # and the card-recharge level is never reached
    for price in (None, float("nan"), float("inf"), 0, -1, "2.75"):
        with pytest.raises(SystemExit):
            led.check("a", price, 57, 3.5)
    with pytest.raises(SystemExit):
        led.check("a", 5.0, 57, 3.5)                              # over the per-run limit
    assert led.reserve("a", 2.75, 57, 3.5) == 2.75
    with pytest.raises(SystemExit):
        led.reserve("b", 2.75, 57, 3.5)                           # an unconfirmed run blocks the next
    led.close("a")
    with pytest.raises(SystemExit):
        led.reserve("a", 2.75, 57, 3.5)                           # never pay twice by accident
    for x in "bc":
        led.reserve(x, 2.75, 57, 3.5)
        led.close(x)
    assert led.spent() == 8.25
    with pytest.raises(SystemExit):
        led.reserve("d", 2.75, 57, 3.5)                           # 11.00 would pass the 9.50 cap
    with pytest.raises(SystemExit):
        led.init(100)                                             # the record can't be reset


def test_no_ledger_means_no_run(tmp_path):
    with pytest.raises(SystemExit):
        budget.Ledger(tmp_path / "none.json").check("a", 1.0, 10, 3.5)


def test_checkpoint_without_weights_is_neither_uploaded_nor_deployed(tmp_path, monkeypatch):
    import types
    from quantguard import common
    c = load_config(None, [f"run_dir={tmp_path}"])
    d = c.ckpt("fp8_ct")
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    calls = []
    hf = types.SimpleNamespace(
        create_repo=lambda *a, **k: calls.append("create"), repo_info=lambda r: types.SimpleNamespace(private=True),
        upload_folder=lambda **k: calls.append("upload"), model_info=lambda r, files_metadata: types.SimpleNamespace(
            siblings=[types.SimpleNamespace(rfilename="model.safetensors", size=online[0])]))
    online = [4]
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=lambda token: hf))
    monkeypatch.setattr(common, "source_ckpt", lambda cfg: "src")
    monkeypatch.setattr(common, "check_derived", lambda *a: None)
    monkeypatch.setattr(common, "get_splits", lambda cfg: None)
    with pytest.raises(SystemExit, match="no weights"):
        P.push_to_hf(c, "fp8_ct", "me/x")
    assert calls == [] and "no weights" in P.preflight(c, "me/x", "fp8_ct")[0]
    (d / "model.safetensors").write_bytes(b"1234")
    P.push_to_hf(c, "fp8_ct", "me/x")
    assert calls == ["create", "upload"] and c.load_result("push_fp8_ct")["repo_id"] == "me/x"
    online[0] = 0                                                          # the upload lost the weights
    with pytest.raises(SystemExit, match="push it again"):
        P.push_to_hf(c, "fp8_ct", "me/x")


# ---- load test under a request limit ----------------------------------------------------------------
def test_batched_load_stays_under_a_request_limit(fake):
    import asyncio
    import quantguard.bench as B
    ep = B.Endpoint(f"{URL}/v1", "qg")
    prompt = lambda i: f"prompt {i}"                                       # noqa: E731
    _state(limit=16)
    plain = asyncio.run(B._sweep(ep, prompt, [16, 32], 64, 8, True))
    assert plain[0]["errors"] == 0 and plain[1]["errors"] > 0              # what happened on Parasail
    rows = asyncio.run(B._batched(ep, prompt, [16, 64, 128], 8, 8, True))
    assert [(r["prompts_at_once"], r["prompts"], r["errors"], r["mean_out_tokens"]) for r in rows] == [
        (16, 128, 0, 8.0), (64, 512, 0, 8.0), (128, 1024, 0, 8.0)]
    assert _state()["max_batch"] == 128
    slow = lambda i: time.sleep(0.002) or f"slow {i}"                      # noqa: E731
    row = asyncio.run(B._batched(ep, slow, [128], 8, 8, True))[0]
    assert row["wall_s"] < 1.5                                             # 2 s of prompt building is not in the time
    _state(no_lists=True)                                                  # a host without this feature: errors, no crash
    rows = asyncio.run(B._batched(ep, prompt, [64], 8, 8, True))
    assert rows[0]["errors"] == 64 and rows[0]["prompts"] == 0
    assert asyncio.run(B._batched(ep, prompt, [64], 8, 8, True, deadline=time.time() - 1)) == []


def test_waits_for_an_endpoint_that_is_online_but_not_ready(fake, monkeypatch):
    import asyncio
    import quantguard.bench as B
    real = B._until_ready
    monkeypatch.setattr(B, "_until_ready", lambda *a: real(*a, timeout=2, pause=0.05))
    ep = B.Endpoint(f"{URL}/v1", "qg")
    _state(refuse_first=20)                                                # what stopped the first FP8 run
    rows = asyncio.run(B._sweep(ep, lambda i: f"p {i}", [1, 8], 16, 8, True))
    assert [r["errors"] for r in rows] == [0, 0] and _state()["refuse_first"] == 0
    _state(refuse_first=10 ** 6)                                           # never ready: give up, so that it gets stopped
    with pytest.raises(RuntimeError, match="429"):
        asyncio.run(B._sweep(ep, lambda i: f"p {i}", [1], 16, 8, True))


def test_shorter_time_limits_reserve_less(tmp_path):
    led = budget.Ledger(tmp_path / "l.json")
    led.init(25)
    for x in "abc":                                                        # the three runs so far, at the old estimate
        led.reserve(x, 3.25, 57, 3.5)
        led.close(x)
    new = budget.Ledger(tmp_path / "l.json", round_minutes=15)
    assert new.available() == 5.25 and new.reserve("fp8", 3.25, 30, 3.5) == 1.625
    new.close("fp8")
    assert new.reserve("gptq", 3.25, 30, 3.5) == 1.625 and new.spent() <= 15


# ---- a whole deployment against the fake Parasail ---------------------------------------------------
@pytest.fixture()
def fake(tmp_path, monkeypatch):
    proc = subprocess.Popen([sys.executable, str(ROOT / "tests" / "fake_servers.py"), str(PORT)],
                            stdout=open(tmp_path / "fake.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(100):
        try:
            httpx.get(f"{URL}/state")
            break
        except httpx.HTTPError:
            time.sleep(0.1)
    monkeypatch.setenv("PARASAIL_API_KEY", "secret-key-123")
    monkeypatch.delenv("HF_READ_TOKEN", raising=False)
    c = load_config(None)
    c["run_dir"] = str(tmp_path / "run")
    c["parasail"].update(api_base=f"{URL}/v1", control_base=f"{URL}/api/v1", poll_seconds=0.05)
    P.ledger(c).init(15.0)
    monkeypatch.setattr(P, "preflight", lambda *a: [])
    import quantguard.bench as B
    monkeypatch.setattr(B, "load_test", lambda *a, **k: {"sweep": []})
    monkeypatch.setattr(B, "endpoint_eval", lambda *a, **k: {})
    real_start, done_files = P._start_watchdog, []
    monkeypatch.setattr(P, "_start_watchdog", lambda *a: done_files.append(real_start(*a)) or done_files[-1])
    yield c, B
    for d in done_files:                  # otherwise a watchdog of this test would act on the next test's server
        d.write_text("ok")
    proc.kill()
    proc.wait()


def _state(**kw):
    return (httpx.post(f"{URL}/state", json=kw) if kw else httpx.get(f"{URL}/state")).json()


def _run(c, label="t_1", **kw):
    return P.deploy_and_test(c, "me/m", "fp8", "H100", label, yes=True, **kw)


def test_deploy_stops_and_settles(fake):
    c, _ = fake
    _state(pause_failures=2)                                      # pausing fails twice, then works
    rec = _run(c)
    assert rec["stop_confirmed"] and _state()["status"] == "OFFLINE" and P.ledger(c).spent() == 2.75


def test_saved_results_hold_no_personal_details_and_extra_fields_are_sent(fake):
    c, _ = fake
    c["parasail"]["create_extra"] = {"limitField": 128}
    rec = _run(c)
    saved = (Path(c["run_dir"]) / "results" / "parasail_t_1.json").read_text()
    assert rec["deployment"]["limitField"] == 128
    assert not any(x in saved for x in ("owner@example.com", "Some Owner", "acct-x"))


def test_extra_fields_cannot_weaken_the_budget(fake):
    c, _ = fake
    for bad in ({"scaleDownPolicy": "NONE"}, {"replicas": 8}, {"autoscaling": True}):
        c["parasail"]["create_extra"] = bad
        with pytest.raises(SystemExit):
            _run(c)
        with pytest.raises(SystemExit):
            Control(f"{URL}/api/v1").create("n", "m", {}, 24, extra=bad)
    assert _state()["created"] == 0 and P.ledger(c).spent() == 0


def test_dry_run_creates_nothing(fake):
    c, _ = fake
    _run(c, dry_run=True)
    assert _state()["created"] == 0 and P.ledger(c).spent() == 0


def test_failed_preflight_creates_nothing(fake, monkeypatch):
    c, _ = fake
    monkeypatch.setattr(P, "preflight", lambda *a: ["not tested locally"])
    with pytest.raises(SystemExit):
        _run(c)
    assert _state()["created"] == 0


@pytest.mark.parametrize("exc", [RuntimeError("crash"), KeyboardInterrupt(), SystemExit(1)])
def test_crash_during_test_still_stops(fake, monkeypatch, exc):
    c, B = fake

    def boom(*a, **k):
        raise exc
    monkeypatch.setattr(B, "load_test", boom)
    with pytest.raises(type(exc)):
        _run(c)
    assert _state()["status"] == "OFFLINE"
    assert [e["state"] for e in P.ledger(c)._load()["entries"]] == ["closed"]


def test_never_online_times_out_and_stops(fake):
    c, _ = fake
    c["parasail"]["startup_minutes"] = 0.01
    _state(never_online=True)
    with pytest.raises(TimeoutError):
        _run(c)
    assert _state()["status"] == "OFFLINE"


def test_pause_that_does_nothing_leads_to_delete(fake):
    _state(ignore_pause=True, status="ONLINE")
    assert Control(f"{URL}/api/v1").stop_confirmed(42, timeout=1, poll=0.05)


def test_unconfirmed_stop_blocks_the_next_run(fake, monkeypatch):
    c, _ = fake
    monkeypatch.setattr(Control, "stop_confirmed", lambda *a, **k: False)
    assert _run(c)["stop_confirmed"] is False
    with pytest.raises(SystemExit):
        _run(c, label="second")
    assert _state()["created"] == 1


def test_refused_create_costs_nothing_but_unclear_create_blocks(fake):
    c, _ = fake
    _state(create_status=422)
    with pytest.raises(RuntimeError):
        _run(c)
    assert P.ledger(c).spent() == 0
    _state(create_status=502)
    with pytest.raises(RuntimeError):
        _run(c)
    assert P.ledger(c).spent() == 2.75
    with pytest.raises(SystemExit):
        _run(c, label="second")


def test_watchdog_stops_deployment_when_program_is_killed(fake, tmp_path):
    c, _ = fake
    _state(status="ONLINE")
    code = ("import sys,time; sys.path.insert(0, sys.argv[1]);"
            "from quantguard import parasail as P; from quantguard.config import load_config;"
            "c = load_config(None, ['run_dir=' + sys.argv[2], 'parasail.control_base=' + sys.argv[3]]);"
            "P._start_watchdog(c, 42, time.time() + 600, 'x'); print('up', flush=True); time.sleep(600)")
    p = subprocess.Popen([sys.executable, "-c", code, str(ROOT), str(tmp_path / "w"), f"{URL}/api/v1"],
                         stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "up"
    time.sleep(2)
    assert _state()["status"] == "ONLINE"
    os.kill(p.pid, signal.SIGKILL)
    p.wait()
    for _ in range(100):
        # wait for its own confirmation: an unfinished watchdog would go on to act on the next test's server
        if "OFFLINE confirmed" in (tmp_path / "w" / "logs" / "watchdog_x.log").read_text():
            assert _state()["status"] == "OFFLINE"
            return
        time.sleep(0.2)
    pytest.fail("the watchdog did not stop the deployment")


def test_secrets_are_removed_from_saved_results(monkeypatch):
    monkeypatch.setenv("HF_READ_TOKEN", "hf_abc")
    out = json.dumps(P.redact({"modelAccessKey": "zzz", "creatorEmail": "zzz", "creatorUserId": 44, "a": ["error with hf_abc inside"]}))
    assert "zzz" not in out and "hf_abc" not in out


def test_devices_choose_cheapest_single_gpu():
    devs = [{"device": "H100", "count": 2, "cost": 1.0}, {"device": "H100", "count": 1, "cost": 3.0},
            {"device": "H100", "count": 1, "cost": 2.75}, {"device": "H100", "count": 1, "cost": None}]
    assert P.choose_device(devs, "h100")["cost"] == 2.75
    with pytest.raises(SystemExit):
        P.choose_device(devs, "B200")
