"""Thin client for Parasail's dedicated-deployment API (https://docs.parasail.io, "Management API")."""
import json
import os
import time

import httpx


class ApiError(RuntimeError):
    def __init__(self, status, msg):
        super().__init__(msg)
        self.status = status


def api_key():
    k = os.environ.get("PARASAIL_API_KEY")
    if not k:
        raise SystemExit("Set PARASAIL_API_KEY (https://www.saas.parasail.io/keys)")
    return k


def status_of(d):
    s = d.get("status")
    return (s.get("status") if isinstance(s, dict) else s) or "UNKNOWN"


def check_extra(extra):
    """Extra create fields must not touch anything that protects the budget."""
    clash = {k for k in extra or {} if k in ("deploymentName", "modelName", "engine", "deviceConfigs", "replicas",
                                             "modelAccessKey", "contextLengthOverride") or "scal" in k.lower()}
    if clash:
        raise SystemExit(f"parasail.create_extra must not set {sorted(clash)}")


class Control:
    def __init__(self, base, key=None):
        self.base = base.rstrip("/")
        self.h = {"Authorization": f"Bearer {key or api_key()}", "Content-Type": "application/json"}

    def _req(self, method, path, **kw):
        r = httpx.request(method, self.base + path, headers=self.h, timeout=60, **kw)
        if r.status_code >= 400:
            raise ApiError(r.status_code, f"{method} {path} -> HTTP {r.status_code}: {r.text[:500]}")
        return r.json() if r.content else {}

    def _model_query(self, path, model, access_key, engine):
        params = {"modelName": model, "engine": engine}
        if access_key:
            params["modelAccessKey"] = access_key       # Parasail's API takes it in the URL: use a read-only token
        return self._req("GET", path, params=params)

    def support(self, model, access_key=None, engine="VLLM"):
        return self._model_query("/dedicated/support", model, access_key, engine)

    def devices(self, model, access_key=None, engine="VLLM"):
        return self._model_query("/dedicated/devices", model, access_key, engine)

    def create(self, name, model, device_cfg, auto_pause_minutes, access_key=None, engine="VLLM", context_length=None,
               extra=None):
        body = {"deploymentName": name, "modelName": model, "engine": engine, "deviceConfigs": [device_cfg],
                "replicas": 1, "scaleDownPolicy": "TIMER",            # Parasail itself pauses it, whatever happens here
                "scaleDownThreshold": int(auto_pause_minutes * 60_000)}
        if access_key:
            body["modelAccessKey"] = access_key
        if context_length:
            body["contextLengthOverride"] = context_length
        check_extra(extra)
        body.update(extra or {})
        return self._req("POST", "/dedicated/deployments", json=body)

    def get(self, dep_id):
        return self._req("GET", f"/dedicated/deployments/{dep_id}")

    def pause(self, dep_id):
        return self._req("POST", f"/dedicated/deployments/{dep_id}/pause")

    def delete(self, dep_id):
        return self._req("DELETE", f"/dedicated/deployments/{dep_id}")

    def wait_online(self, dep_id, timeout, poll=15):
        t0, last = time.time(), None
        while time.time() - t0 < timeout:
            try:
                d = self.get(dep_id)
            except (ApiError, httpx.HTTPError, ValueError) as e:      # one bad reply must not end a paid run
                print(f"  status check failed, trying again: {e!r}"[:200], flush=True)
                time.sleep(poll)
                continue
            st = status_of(d)
            if st != last:
                print(f"  [{time.time() - t0:5.0f}s] status {st}", flush=True)
                last = st
            if st == "ONLINE":
                return d
            if st == "ERROR":
                raise RuntimeError(f"deployment {dep_id} went to ERROR: {json.dumps(d.get('status'))[:600]}")
            time.sleep(poll)
        raise TimeoutError(f"deployment {dep_id} was not ONLINE after {timeout:.0f}s")

    def stop_confirmed(self, dep_id, timeout=600, poll=5, gone_ok=False):
        """Pause, and keep trying until Parasail reports OFFLINE. If half the time passes without that, delete the
        deployment (it can be recreated; the money can't). Returns False if stopping could not be confirmed.
        gone_ok: accept "404 not found" as stopped, for a deployment the user deleted by hand."""
        t0 = time.time()
        while True:
            try:
                d = self.get(dep_id)
                st = status_of(d)
                if st == "OFFLINE":
                    return True
                if time.time() - t0 > timeout / 2:
                    print(f"  still {st}: deleting the deployment instead", flush=True)
                    self.delete(dep_id)
                    gone_ok = True
                elif st != "STOPPING":
                    self.pause(dep_id)
            except ApiError as e:
                if e.status == 404 and gone_ok:
                    return True
                print(f"  pause attempt failed, trying again: {e}"[:300], flush=True)
            except (httpx.HTTPError, ValueError) as e:
                print(f"  pause attempt failed, trying again: {e!r}"[:300], flush=True)
            if time.time() - t0 > timeout:
                return False
            time.sleep(poll)
