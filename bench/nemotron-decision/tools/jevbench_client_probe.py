import inspect
import jevbench as jb
from jevbench.api import SystemOneHTTP

print("=== jevbench.systemone source ===")
print(inspect.getsource(jb.systemone))
print("=== SystemOneHTTP init/request (truncated) ===")
src = inspect.getsource(SystemOneHTTP)
print(src[:7000])
print("=== Report public attrs ===")
print([m for m in dir(jb.Report) if not m.startswith("_")])
print("=== evaluate source head ===")
print(inspect.getsource(jb.evaluate)[:5000])
