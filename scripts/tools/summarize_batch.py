import json

P = "/mnt/c/Users/admin/Documents/deepseek-harness/default-workspace/wsl-setup/batch_eval_results.json"
d = json.load(open(P, encoding="utf-8"))
rows = d.get("results") or []
ok = [r for r in rows if r.get("status") == "done"]
print("done %d / %d" % (len(ok), len(rows)))
print("%-24s %-30s %-12s %-8s %s" % ("model", "task", "status", "score", "samples"))
for r in sorted(rows, key=lambda x: (str(x.get("model")), str(x.get("task")))):
    print("%-24s %-30s %-12s %-8s %s" % (
        r.get("model"), r.get("task"), r.get("status"),
        r.get("score") if r.get("score") is not None else "-",
        r.get("samples") if r.get("samples") is not None else "-"))
