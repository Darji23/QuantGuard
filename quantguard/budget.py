"""The spending guard for Parasail. Standard library only.

A ledger file records every run BEFORE it can cost anything, at its worst-case price. A new run is refused when
worst case + everything already spent or reserved could pass the cap, or when an earlier run was never confirmed stopped.
"""
import json
import math
import os
import time
from pathlib import Path

ABSOLUTE_CAP = 15.0          # dollars, all runs together. The config can lower this, never raise it.


class BudgetError(SystemExit):
    """Stops the program with a message; nothing was spent."""


class Ledger:
    def __init__(self, path, max_total=ABSOLUTE_CAP, floor=5.5, round_minutes=60):
        self.path = Path(path)
        self.max_total = min(float(max_total), ABSOLUTE_CAP)
        self.floor = float(floor)
        self.round = max(1, round_minutes)

    # ---- file ------------------------------------------------------------------
    def _load(self):
        if not self.path.exists():
            raise BudgetError("[budget] no ledger yet. Look up your credit in the Parasail dashboard, then run:\n"
                              "  python -m quantguard parasail budget --init-balance <dollars>")
        return json.loads(self.path.read_text())

    def _save(self, d):
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            f.write(json.dumps(d, indent=2))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def init(self, balance):
        if self.path.exists():
            raise BudgetError(f"[budget] {self.path} already exists; it is the record of what was spent. Not replaced.")
        if not (isinstance(balance, (int, float)) and math.isfinite(balance) and balance > 0):
            raise BudgetError("[budget] the balance must be a positive number")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._save({"starting_balance": float(balance), "entries": []})

    # ---- numbers ---------------------------------------------------------------
    def cap(self):
        return max(0.0, min(self.max_total, self._load()["starting_balance"] - self.floor))

    def spent(self):
        """Closed runs at their recorded cost, everything else at its worst case."""
        return sum(e["cost"] if e["state"] == "closed" else e["worst"] for e in self._load()["entries"])

    def available(self):
        return self.cap() - self.spent()

    def cost(self, price, minutes):
        return price * math.ceil(max(minutes, 0.01) / self.round) * self.round / 60

    # ---- runs ------------------------------------------------------------------
    def check(self, label, price, minutes, per_run_cap):
        """Raise unless this run is safe even in the worst case. Returns that worst case in dollars."""
        d = self._load()
        stuck = [e for e in d["entries"] if e["state"] == "open"]
        if stuck:
            raise BudgetError(f"[budget] run '{stuck[0]['label']}' (deployment {stuck[0].get('id')}) was never confirmed "
                              "stopped. Check the dashboard, then: python -m quantguard parasail pause --id <id>")
        if any(e["label"] == label for e in d["entries"]):
            raise BudgetError(f"[budget] '{label}' already ran. Use a new --label if you really want to pay again.")
        if not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0:
            raise BudgetError(f"[budget] the hourly price is unknown ({price!r}), so the cap can't be guaranteed")
        worst = self.cost(price, minutes)
        if worst > per_run_cap + 1e-9:
            raise BudgetError(f"[budget] worst case ${worst:.2f} is above the per-run limit ${per_run_cap:.2f}")
        if worst > self.available() + 1e-9:
            raise BudgetError(f"[budget] worst case ${worst:.2f} is more than the ${self.available():.2f} left "
                              f"(cap ${self.cap():.2f}, spent or reserved ${self.spent():.2f})")
        return worst

    def reserve(self, label, price, minutes, per_run_cap):
        worst = self.check(label, price, minutes, per_run_cap)
        d = self._load()
        d["entries"].append({"label": label, "price": price, "worst": worst, "state": "open", "id": None,
                             "start": time.time()})
        self._save(d)
        return worst

    def _edit(self, match, **kw):
        d = self._load()
        hit = [e for e in d["entries"] if e["state"] == "open" and match(e)]
        for e in hit:
            e.update(kw)
        self._save(d)
        return hit

    def set_id(self, label, dep_id):
        self._edit(lambda e: e["label"] == label, id=str(dep_id))

    def release(self, label):
        """Parasail definitely refused to create the deployment: nothing was billed."""
        d = self._load()
        d["entries"] = [e for e in d["entries"] if not (e["label"] == label and e["state"] == "open")]
        self._save(d)

    def close(self, label=None, dep_id=None, now=None):
        """Call only after the deployment is confirmed OFFLINE (or deleted)."""
        now = now or time.time()
        d = self._load()
        for e in d["entries"]:
            if e["state"] == "open" and (e["label"] == label or (dep_id is not None and e["id"] == str(dep_id))):
                e.update(state="closed", minutes=(now - e["start"]) / 60,
                         cost=self.cost(e["price"], (now - e["start"]) / 60))
        self._save(d)

    def add_fixed(self, label, dollars):
        """Small serverless cost, recorded at its upper bound before the calls are made."""
        if not (math.isfinite(dollars) and 0 <= dollars <= self.available()):
            raise BudgetError(f"[budget] {label}: ${dollars:.2f} is more than the ${self.available():.2f} left")
        d = self._load()
        d["entries"].append({"label": f"{label} {time.strftime('%Y-%m-%d %H:%M:%S')}", "state": "closed", "id": None,
                             "price": 0, "worst": dollars, "cost": dollars, "start": time.time()})
        self._save(d)

    def summary(self):
        d = self._load()
        lines = [f"[budget] starting credit ${d['starting_balance']:.2f} | cap ${self.cap():.2f} | "
                 f"spent or reserved ${self.spent():.2f} | left ${self.available():.2f}"]
        for e in d["entries"]:
            lines.append(f"  {e['label']:<32} {e['state']:<7} ${e.get('cost', e['worst']):.2f}"
                         + (f"  deployment {e['id']}" if e.get("id") else ""))
        return "\n".join(lines)
