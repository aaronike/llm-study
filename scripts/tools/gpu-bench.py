import time
import torch

print("torch:", torch.__version__, "cuda:", torch.version.cuda)
print("device:", torch.cuda.get_device_name(0))
print("capability:", torch.cuda.get_device_capability(0))

# 1) big matmul TFLOPS (bf16)
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
for _ in range(5):
    y = x @ x
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(20):
    y = x @ x
torch.cuda.synchronize()
dt = time.perf_counter() - t
print(f"matmul bf16: {2 * 4096**3 * 20 / dt / 1e12:.1f} TFLOPS")

# 2) small-kernel launch overhead: 1000 tiny elementwise ops
a = torch.randn(1024, device="cuda")
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(1000):
    a.mul_(1.0001)
torch.cuda.synchronize()
print(f"1000 tiny kernels: {(time.perf_counter() - t) * 1e3:.1f} ms")

# 3) device->host sync latency (this is what sampling pays per step)
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(200):
    _ = torch.cuda.current_stream().synchronize()
print(f"sync latency: {(time.perf_counter() - t) / 200 * 1e6:.1f} us")

# 4) pinned memory availability
try:
    p = torch.empty(1024, device="cpu", pin_memory=True)
    print("pinned alloc: OK")
except Exception as e:
    print("pinned alloc: FAIL", e)
print("torch.cuda.is_initialized:", torch.cuda.is_initialized())
