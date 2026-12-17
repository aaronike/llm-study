import json
import sys
import urllib.error
import urllib.request

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8004/v1/systemone"
model = sys.argv[2] if len(sys.argv) > 2 else "nemotron-3.5-decision-8b"
payload = {
    "model": model,
    "state": {"ticket": "The service is down."},
    "questions": {
        "team": {
            "type": "choice",
            "instructions": "Which team should handle this ticket?",
            "criteria": {
                "billing": "Payments and invoices",
                "operations": "Service outages",
            },
        },
        "urgent": {
            "type": "noul",
            "instructions": "Does the ticket need urgent attention?",
        },
        "severity": {
            "type": "score",
            "instructions": "How severe is the service impact?",
            "criteria": ["Low impact", "Degraded service", "Service unavailable"],
        },
    },
}
req = urllib.request.Request(
    url,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
print("POST", url, flush=True)
try:
    with urllib.request.urlopen(req, timeout=180) as r:
        print("HTTP", r.status)
        print(json.dumps(json.loads(r.read().decode("utf-8")), indent=2, ensure_ascii=False))
except urllib.error.HTTPError as e:
    print("HTTP", e.code)
    print(e.read().decode("utf-8", errors="replace"))
    raise
