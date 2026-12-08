"""Retraining trigger policy.

Retrain when either:
1. the drift check raised an alert on each of the last 3 calendar days (UTC), or
2. the accuracy measured on newly labelled data is more than 5 percentage points below the
   accuracy the model was accepted with (Lab 8: 92.30 %, so below 87.30 %).
"5 %" is read as 5 percentage points; read as 5 % of 92.30 % it would be 87.69 %.
One day of drift is not enough: a single unusual batch (one customer, one camera) should
not start a retraining that costs compute and needs a new round of tests.
"""
import json
from pathlib import Path

DRIFT_DAYS = 3
MAX_ACCURACY_DROP = 0.05


def daily_alerts(alerts_path: Path) -> dict:
    """{'YYYY-MM-DD': True} for every day with at least one drift alert in logs/alerts.jsonl."""
    days = {}
    path = Path(alerts_path)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("alert"):
                days[r["time"][:10]] = True
    return days


def retrain_decision(alert_by_day: list, accuracy_now=None, accuracy_accepted=0.9230):
    """alert_by_day: one bool per calendar day, oldest first (True = a drift alert that day).
    accuracy_now: accuracy on newly labelled data, or None if there is none yet.
    Returns (retrain, reason)."""
    if accuracy_now is not None and accuracy_accepted - accuracy_now > MAX_ACCURACY_DROP:
        return True, (f"accuracy {accuracy_now:.4f} is {100 * (accuracy_accepted - accuracy_now):.2f} points "
                      f"below the accepted {accuracy_accepted:.4f} (limit {100 * MAX_ACCURACY_DROP:.0f})")
    recent = alert_by_day[-DRIFT_DAYS:]
    if len(recent) == DRIFT_DAYS and all(recent):
        return True, f"drift alert on each of the last {DRIFT_DAYS} days"
    return False, "no trigger"
