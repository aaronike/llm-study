import json
import urllib.error
import urllib.request

URL = "http://127.0.0.1:8004/v1/systemone"
BASE = {
    "model": "nemotron-3.5-decision-8b",
    "state": {"ticket": "The service is down."},
    "questions": {
        "team": {
            "type": "choice",
            "instructions": "Which team should handle this ticket?",
            "criteria": {"billing": "Payments and invoices", "operations": "Service outages"},
        },
        "urgent": {"type": "noul", "instructions": "Does the ticket need urgent attention?"},
        "severity": {
            "type": "score",
            "instructions": "How severe is the service impact?",
            "criteria": ["Low impact", "Degraded service", "Service unavailable"],
        },
    },
}


def call(payload, name):
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.loads(r.read().decode("utf-8"))
            print(name, "HTTP", r.status, json.dumps(data.get("answers"), ensure_ascii=False))
            print(name, "usage", data.get("usage"))
            return data
    except urllib.error.HTTPError as e:
        print(name, "HTTP", e.code, e.read().decode("utf-8", errors="replace")[:1000])
        return None


a = call(BASE, "accuracy-default")
b = call({**BASE, "read_kwargs": {"decision_attention_layout": "state_sees_no_questions"}}, "throughput-override")
if a and b:
    print("probabilities changed:", a.get("answers") != b.get("answers"))
