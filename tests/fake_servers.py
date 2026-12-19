"""Fake OpenAI-compatible inference server + fake Parasail control API, for smoke tests only."""
import asyncio
import json
import re
import sys

from aiohttp import web

ANSWER = json.dumps([{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}])
STATE = {"polls": 0, "status": "STARTING", "created": 0, "pause_failures": 0, "never_online": False,
         "ignore_pause": False, "limit": None, "open": 0, "no_lists": False, "refuse_first": 0, "max_batch": 0, "create_status": 200, "body": None}
NAME = "qg"


async def models(_):
    return web.json_response({"data": [{"id": NAME}]})


async def completions(req):
    """Refuses requests above STATE["limit"], like Parasail, and answers a list of prompts with one choice each."""
    if STATE["refuse_first"] > 0:                  # online, but the gateway is not ready
        STATE["refuse_first"] -= 1
        return web.json_response({"error": {"message": "Concurrent request limit reached."}}, status=429)
    if STATE["limit"] is not None and STATE["open"] >= STATE["limit"]:
        return web.json_response({"error": {"message": "Concurrent request limit reached."}}, status=429)
    STATE["open"] += 1
    try:
        return await _completions(req)
    finally:
        STATE["open"] -= 1


async def _completions(req):
    body = await req.json()
    if isinstance(body["prompt"], list):
        if STATE["no_lists"]:
            return web.json_response({"error": {"message": "prompt must be a string"}}, status=400)
        STATE["max_batch"] = max(STATE["max_batch"], len(body["prompt"]) * STATE["open"])
        await asyncio.sleep(0.05)
        n = len(body["prompt"])
        assert len(set(body["prompt"])) == n
        return web.json_response({"choices": [{"index": i, "text": "x"} for i in range(n)],
                                  "usage": {"prompt_tokens": 50 * n, "completion_tokens": body["max_tokens"] * n}})
    if not body.get("stream"):
        return web.json_response({"choices": [{"text": ANSWER}], "usage": {"prompt_tokens": 10, "completion_tokens": 9}})
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(req)
    n = min(body.get("max_tokens", 16), 12)
    for i in range(n):
        await asyncio.sleep(0.005)
        await resp.write(f"data: {json.dumps({'choices': [{'text': f'tok{i} '}]})}\n\n".encode())
    if body.get("stream_options", {}).get("include_usage"):
        await resp.write(f"data: {json.dumps({'choices': [], 'usage': {'prompt_tokens': 50, 'completion_tokens': n}})}\n\n".encode())
    await resp.write(b"data: [DONE]\n\n")
    return resp


async def chat(req):
    body = await req.json()
    content = ANSWER
    if "Write ONE realistic" in body["messages"][-1]["content"]:
        content = "What's the weather in Oslo in fahrenheit?"
    return web.json_response({"choices": [{"message": {"content": content}}],
                              "usage": {"prompt_tokens": 40, "completion_tokens": 12}})


async def support(_):
    return web.json_response({"supported": True})


async def devices(_):
    return web.json_response([
        {"device": "RTX4090", "count": 1, "displayName": "RTX 4090", "cost": 0.6, "recommended": False,
         "limitedContext": False, "available": True, "selected": False},
        {"device": "H100", "count": 1, "displayName": "H100 SXM", "cost": 2.75, "recommended": True,
         "limitedContext": False, "available": True, "selected": False}])


async def create(req):
    body = await req.json()
    if STATE["create_status"] != 200:
        return web.json_response({"error": "refused"}, status=STATE["create_status"])
    assert body["deviceConfigs"][0]["selected"] is True
    assert body["scaleDownPolicy"] == "TIMER" and 0 < body["scaleDownThreshold"] <= 3_600_000
    assert re.fullmatch(r"[a-z0-9-]+", body["deploymentName"]) and body["replicas"] == 1
    STATE.update(polls=0, status="STARTING", created=STATE["created"] + 1)
    return web.json_response({"id": 42, "status": {"status": "STARTING"}, "externalAlias": "qg", "accountName": "acct-x",
                              "creatorEmail": "owner@example.com", "creatorUsername": "Some Owner", **{
                                  k: v for k, v in body.items() if k == "limitField"}})


async def get_dep(_):
    STATE["polls"] += 1
    if STATE["status"] == "STARTING" and STATE["polls"] >= 2 and not STATE["never_online"]:
        STATE["status"] = "ONLINE"
    return web.json_response({"id": 42, "status": {"status": STATE["status"]}, "externalAlias": "qg"})


async def pause(_):
    if STATE["pause_failures"] > 0:
        STATE["pause_failures"] -= 1
        return web.json_response({"error": "busy"}, status=503)
    if STATE["ignore_pause"]:
        return web.json_response({"ok": True})
    STATE["status"] = "OFFLINE"
    print("FAKE-PARASAIL: paused", flush=True)
    return web.json_response({"ok": True})


async def delete(_):
    STATE["status"] = "OFFLINE"
    print("FAKE-PARASAIL: deleted", flush=True)
    return web.json_response({})


async def control_state(req):
    """Tests read and set the fake's behaviour here."""
    if req.method == "POST":
        STATE.update(await req.json())
    return web.json_response(STATE)


def main(port, name="qg"):
    global NAME
    NAME = name
    app = web.Application()
    app.add_routes([web.get("/v1/models", models), web.post("/v1/completions", completions),
                    web.post("/v1/chat/completions", chat),
                    web.get("/api/v1/dedicated/support", support), web.get("/api/v1/dedicated/devices", devices),
                    web.post("/api/v1/dedicated/deployments", create), web.get("/api/v1/dedicated/deployments/{i}", get_dep),
                    web.post("/api/v1/dedicated/deployments/{i}/pause", pause),
                    web.delete("/api/v1/dedicated/deployments/{i}", delete),
                    web.get("/state", control_state), web.post("/state", control_state)])
    web.run_app(app, port=port, print=None)


if __name__ == "__main__":
    main(int(sys.argv[1]))
