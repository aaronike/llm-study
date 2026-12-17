import importlib.metadata as md
import importlib.util as iu
import inspect
from pathlib import Path

for name in ["datasets", "pandas", "pyarrow", "requests", "httpx", "sklearn"]:
    spec = iu.find_spec(name)
    try:
        ver = md.version(name) if spec else None
    except md.PackageNotFoundError:
        ver = "dist-missing"
    print(f"{name}: spec={bool(spec)} version={ver}")

import jevbench as jb

print("\njevbench module:", jb.__file__)
print("jevbench attrs:", [x for x in dir(jb) if not x.startswith("_")])
for name in ["systemone", "evaluate", "Report", "evaluate_suite", "load"]:
    obj = getattr(jb, name, None)
    if obj is None:
        continue
    try:
        sig = inspect.signature(obj)
    except Exception as e:
        sig = f"<{e}>"
    print(f"\n{name}: {sig}")
    doc = inspect.getdoc(obj) or ""
    print(doc[:1800])

pkg = Path(jb.__file__).parent
print("\npackage files:")
for p in sorted(pkg.rglob("*")):
    if p.is_file():
        print(" ", p.relative_to(pkg), p.stat().st_size)
