#!/usr/bin/env python3
"""CPU-only FP8 quantization drift probe for SmolLM2-135M-Instruct.

No GPU, no vLLM engine involved. Everything runs in the /opt/venv CPU torch.

What it measures
----------------
1. Weight-level error (all 120 vLLM-quantized linear modules):
   simulate `fp8_per_tensor_static` -> scale = max_abs / 448, then a *faithful*
   torch.float8_e4m3fn round-trip (true E4M3 exponent rounding, not the naive
   uniform round(x/scale) approximation). Because vLLM fuses q/k/v into
   `qkv_proj` and gate/up into `gate_up_proj` before choosing the per-tensor
   scale, the fused tensor shares one scale -- replicated here.
2. Output drift: load the same checkpoint with transformers (float32 CPU),
   record every decoder-layer output + final logits on a fixed text, replace
   the 120 linear weights with their FP8-simulated (dequantized) versions and
   re-run. Metrics: cosine / relative L2 per layer, logits KL(bf16||fp8),
   top-1 / top-5 agreement, greedy text.
3. Two activation modes:
   - `weight_only`: weights quantized, bf16 activations (a pure weight-error
     lower bound; this is what the task asked to simulate).
   - `w8a8`: additionally quantize each linear input with *dynamic per-token*
     E4M3 scaling -- this is what vLLM's online `fp8_per_tensor` does on the
     Cutlass kernel (`Fp8PerTensorOnlineLinearMethod.activation_quant_key =
     kFp8DynamicTokenSym`). Closer to production drift.
4. Mixed-precision sweeps: keep selected module types / whole layers in bf16,
   measure KL recovery. Includes a per-layer leave-one-out (30 runs) that
   measures the actual benefit of keeping that layer bf16, plus a comparison
   of that ranking against the naive per-layer output-drift ranking.

Output: quant_data.json next to this script (override with argv[1]).

Run:  /opt/venv/bin/python quant_drift.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "/models/SmolLM2-135M-Instruct"
HERE = Path(__file__).resolve().parent
OUT_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "quant_data.json"

FP8_MAX = 448.0  # torch.float8_e4m3fn max representable magnitude
DTYPE = torch.float32  # CPU: float32 is fastest and cleanest for drift maths
N_LAYERS = 30
E4M3_MIN_SCALE = 1e-12

TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "Machine learning models are often compressed before deployment, because "
    "smaller weights need less memory and fewer memory reads per token. "
    "Quantization maps high precision floating point weights onto a grid with "
    "a much smaller number of bits, and the mapping is usually affine. "
    "The capital of France is Paris, and the capital of Japan is Tokyo. "
    "In a quiet village by the river, an old clockmaker repaired a broken "
    "watch that had been in his family for three generations. "
    "Water boils at one hundred degrees Celsius at sea level, while the "
    "summit of Mount Everest is cold enough to freeze it in minutes. "
    "A compiler translates source code into machine instructions, and an "
    "interpreter evaluates the program statement by statement. "
    "The library opens at nine in the morning and closes at six in the evening. "
    "Birds migrate south when the days grow shorter, following ancient routes. "
    "The engineer measured the signal twice before writing down the result. "
    "A good story has a beginning, a middle, and an ending that surprises. "
    "During the winter the river freezes, and the children skate on the ice. "
    "The museum contains paintings from every century since the Renaissance. "
    "Numbers can be written in decimal, binary, or hexadecimal notation. "
    "A small change in the initial conditions can grow into a large change."
)

GENERATION_PROMPT = "The capital of France is"
MAX_NEW_TOKENS = 20


# ---------------------------------------------------------------------------
# FP8 helpers
# ---------------------------------------------------------------------------
def simulate_fp8_per_tensor(weight: torch.Tensor, scale: float | None = None):
    """Per-tensor FP8 E4M3 quantize-dequantize (true E4M3 exponent rounding).

    vLLM's `fp8_per_tensor_static` computes `scale = max_abs / 448` from the
    (fused) weight tensor, stores fp8 e4m3 codes and applies the fp32 scale on
    the fly. Here we return the dequantized weight, i.e. exactly what the GEMM
    consumes after scaling.
    """
    w = weight.detach().to(torch.float32)
    if scale is None:
        amax = float(w.abs().max().item())
        scale = amax / FP8_MAX if amax > 0 else 1.0
    if scale <= 0:
        scale = 1.0
    q = (w / scale).to(torch.float8_e4m3fn).to(torch.float32) * scale
    return q, float(scale)


def simulate_uniform_round(weight: torch.Tensor, scale: float | None = None):
    """The naive `clamp(round(x/scale), -448, 448)` formula.

    Kept only as a rounding-scheme comparison: it is a *uniform* 897-level
    grid, not E4M3 (E4M3 has a 3-bit mantissa, i.e. roughly 2^-3 relative
    steps). It understates FP8 weight error by several times.
    """
    w = weight.detach().to(torch.float32)
    if scale is None:
        amax = float(w.abs().max().item())
        scale = amax / FP8_MAX if amax > 0 else 1.0
    if scale <= 0:
        scale = 1.0
    q = torch.clamp(torch.round(w / scale), -FP8_MAX, FP8_MAX) * scale
    return q, float(scale)


def simulate_int4_group(weight: torch.Tensor, group_size: int = 64):
    """Symmetric INT4 weight-only quantization, one scale per 128 input
    channels (the llm-compressor / compressed-tensors W4A16 default shape).

    Activations stay 16-bit (W4A16), so this is *not* comparable with W8A8
    directly -- it is a size/accuracy trade-off row in the comparison table.
    """
    w = weight.detach().to(torch.float32)
    rows, cols = w.shape
    pad = (-cols) % group_size
    if pad:
        wpad = torch.zeros((rows, cols + pad), dtype=torch.float32)
        wpad[:, :cols] = w
    else:
        wpad = w
    g = wpad.reshape(rows, -1, group_size)
    scale = g.abs().amax(dim=-1, keepdim=True) / 7.0  # signed int4: -8..7
    scale = torch.clamp(scale, min=1e-12)
    q = torch.clamp(torch.round(g / scale), -8, 7) * scale
    q = q.reshape(rows, -1)[:, :cols]
    return q.to(torch.float32)


def quantize_activations_dynamic_token(x: torch.Tensor) -> torch.Tensor:
    """Dynamic per-token E4M3 activation quantization (vLLM Cutlass W8A8 path).

    One scale per token row: scale = row_absmax / 448. This is what
    `kFp8DynamicTokenSym` does; it is much more outlier-robust than a static
    per-tensor activation scale.
    """
    if x.dim() < 2:
        x2 = x.reshape(1, -1)
        reshape = x.shape
    else:
        x2 = x.reshape(-1, x.shape[-1])
        reshape = None
    amax = x2.abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(amax / FP8_MAX, min=E4M3_MIN_SCALE)
    q = (x2 / scale).to(torch.float8_e4m3fn).to(torch.float32) * scale
    if reshape is not None:
        return q.reshape(reshape)
    return q.reshape(x.shape)


def rel_err(q: torch.Tensor, w: torch.Tensor) -> float:
    denom = float(w.norm().item())
    return float((q - w).norm().item() / denom) if denom else 0.0


def cosine(q: torch.Tensor, w: torch.Tensor) -> float:
    a = q.flatten().to(torch.float64)
    b = w.flatten().to(torch.float64)
    na, nb = float(a.norm().item()), float(b.norm().item())
    if not na or not nb:
        return 1.0
    return float(torch.dot(a, b).item() / (na * nb))


def spearman(xs, ys) -> float:
    """Spearman rank correlation for small lists (no scipy)."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for rank, idx in enumerate(order):
            r[idx] = float(rank)
        return r
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return num / (dx * dy) if dx and dy else 0.0


# ---------------------------------------------------------------------------
# Module discovery (HF naming -> vLLM fused groups)
# ---------------------------------------------------------------------------
def linear_specs():
    """[(group_id, module_type, layer_idx, [hf_module_names])] for the 120
    vLLM-quantized linear modules (30 layers x 4 fused modules)."""
    specs = []
    for i in range(N_LAYERS):
        specs.append((f"layer{i}.qkv", "qkv", i, [
            f"model.layers.{i}.self_attn.q_proj",
            f"model.layers.{i}.self_attn.k_proj",
            f"model.layers.{i}.self_attn.v_proj",
        ]))
        specs.append((f"layer{i}.o", "o", i, [f"model.layers.{i}.self_attn.o_proj"]))
        specs.append((f"layer{i}.gate_up", "gate_up", i, [
            f"model.layers.{i}.mlp.gate_proj",
            f"model.layers.{i}.mlp.up_proj",
        ]))
        specs.append((f"layer{i}.down", "down", i, [f"model.layers.{i}.mlp.down_proj"]))
    return specs


def build_quantized_weights(model, specs):
    """Quantize each fused group once; return originals, fp8/int4 copies, records."""
    modules = dict(model.named_modules())
    originals: dict[str, torch.Tensor] = {}
    quantized: dict[str, dict[str, torch.Tensor]] = {}
    quantized_int4: dict[str, dict[str, torch.Tensor]] = {}
    records = []
    uniform_rels = []
    int4_rels = []
    for gid, mtype, layer_idx, names in specs:
        shards = []
        for name in names:
            w = modules[name].weight.detach().clone()
            originals[name] = w
            shards.append((name, w))
        # vLLM fuses these projections into ONE tensor before picking the
        # per-tensor scale, so all shards of a fused module share one scale.
        amax = max(float(w.abs().max().item()) for _, w in shards if w.numel())
        scale = amax / FP8_MAX if amax > 0 else 1.0
        quantized[gid] = {}
        quantized_int4[gid] = {}
        numel = 0
        s_num = s_den = 0.0
        u_num = u_den = 0.0
        i4_num = i4_den = 0.0
        cos_vals = []
        for name, w in shards:
            q, _ = simulate_fp8_per_tensor(w, scale)
            qu, _ = simulate_uniform_round(w, scale)
            q4 = simulate_int4_group(w)
            quantized[gid][name] = q
            quantized_int4[gid][name] = q4
            numel += int(w.numel())
            s_num += float((q - w).pow(2).sum().item())
            s_den += float(w.pow(2).sum().item())
            u_num += float((qu - w).pow(2).sum().item())
            u_den += float(w.pow(2).sum().item())
            i4_num += float((q4 - w).pow(2).sum().item())
            i4_den += float(w.pow(2).sum().item())
            cos_vals.append(cosine(q, w))
        records.append({
            "group": gid, "module": mtype, "layer": layer_idx,
            "rel_err": math.sqrt(s_num / s_den) if s_den else 0.0,
            "cos": sum(cos_vals) / len(cos_vals),
            "scale": float(scale), "numel": numel,
            "numel_bf16_bytes": numel * 2, "numel_fp8_bytes": numel,
        })
        uniform_rels.append(math.sqrt(u_num / u_den) if u_den else 0.0)
        int4_rels.append(math.sqrt(i4_num / i4_den) if i4_den else 0.0)
    return originals, quantized, quantized_int4, records, uniform_rels, int4_rels


def apply_config(model, specs, originals, quantized, keep_layers=(), keep_types=(),
                 weight_kind="fp8", quantized_int4=None):
    """Put either FP8/INT4-simulated or original bf16 weights in place."""
    modules = dict(model.named_modules())
    kept = 0
    with torch.no_grad():
        for gid, mtype, layer_idx, names in specs:
            skip = (layer_idx in keep_layers) or (mtype in keep_types)
            kept += 1 if skip else 0
            for name in names:
                if skip:
                    modules[name].weight.copy_(originals[name])
                elif weight_kind == "int4":
                    modules[name].weight.copy_(quantized_int4[gid][name])
                else:
                    modules[name].weight.copy_(quantized[gid][name])
    return kept


def restore_weights(model, originals):
    modules = dict(model.named_modules())
    with torch.no_grad():
        for name, w in originals.items():
            modules[name].weight.copy_(w)


# ---------------------------------------------------------------------------
# Forward capture
# ---------------------------------------------------------------------------
def capture_forward(model, input_ids, quant_act_modules=None, capture_layers=True):
    """One forward. Optionally quantizes the input of every module in
    `quant_act_modules` with dynamic per-token E4M3 scaling.

    Returns (per-layer hidden states | None, logits, per-layer base-norm info).
    """
    layers = model.model.layers
    modules = dict(model.named_modules())
    outs: dict[int, torch.Tensor] = {}
    handles = []

    if capture_layers:
        def make_hook(idx):
            def hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                outs[idx] = h.detach().to(torch.float32).clone()
            return hook
        for i in range(len(layers)):
            handles.append(layers[i].register_forward_hook(make_hook(i)))

    if quant_act_modules:
        def pre_hook(_mod, args):
            return (quantize_activations_dynamic_token(args[0]),) + tuple(args[1:])
        for name in quant_act_modules:
            handles.append(modules[name].register_forward_pre_hook(pre_hook))

    try:
        with torch.no_grad():
            res = model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    hidden = [outs[i] for i in range(len(layers))] if capture_layers else None
    return hidden, res.logits.detach().to(torch.float32).clone()


def layer_drift(base_hidden, fp8_hidden):
    out = []
    for i, (b, q) in enumerate(zip(base_hidden, fp8_hidden)):
        # mean per-token L2 norm of the baseline output (to expose outliers)
        b_norm = b.norm(dim=-1).mean()
        out.append({
            "layer": i,
            "cos": cosine(q, b),
            "rel_err": rel_err(q, b),
            "abs_err": float((q - b).norm().item()),
            "base_l2_norm": float(b_norm.item()),
            "base_max_abs": float(b.abs().max().item()),
        })
    return out


def logits_metrics(base_logits, fp8_logits):
    b = base_logits.float()
    q = fp8_logits.float()
    logp = torch.log_softmax(b, dim=-1)
    logq = torch.log_softmax(q, dim=-1)
    p = logp.exp()
    qp = logq.exp()
    kl = (p * (logp - logq)).sum(-1)          # KL(base || fp8)
    kl_rev = (qp * (logq - logp)).sum(-1)     # KL(fp8 || base)
    top1_b = b.argmax(-1)
    top1_q = q.argmax(-1)
    agree = (top1_b == top1_q).float().mean()
    top5_b = b.topk(5, dim=-1).indices
    top5_q = q.topk(5, dim=-1).indices
    inter = torch.tensor(
        [len(set(a.tolist()) & set(c.tolist()))
         for a, c in zip(top5_b.flatten(0, -2).reshape(-1, 5),
                         top5_q.flatten(0, -2).reshape(-1, 5))],
        dtype=torch.float32).mean()
    flat_kl = kl.flatten()
    order = torch.argsort(flat_kl, descending=True)
    worst = [{"pos": int(i), "kl": float(flat_kl[i])} for i in order[:5]]
    return {
        "kl_mean": float(kl.mean().item()),
        "kl_max": float(kl.max().item()),
        "kl_p95": float(flat_kl.quantile(0.95).item()),
        "kl_median": float(flat_kl.median().item()),
        "kl_symmetric_mean": float((0.5 * (kl + kl_rev)).mean().item()),
        "top1_agree": float(agree.item()),
        "top5_overlap": float(inter.item()),
        "mean_top1_prob_base": float(p.max(-1).values.mean().item()),
        "mean_top1_prob_fp8": float(q.softmax(-1).max(-1).values.mean().item()),
        "logit_rel_err": rel_err(q, b),
        "logit_mse": float((q - b).pow(2).mean().item()),
        "n_tokens": int(b.shape[0] * b.shape[1]),
        "worst_positions": worst,
        "kl_per_position": [round(float(v), 6) for v in flat_kl.tolist()],
    }


def greedy_generate(model, tokenizer, prompt, max_new_tokens=MAX_NEW_TOKENS,
                    quant_act_modules=None):
    modules = dict(model.named_modules())
    handles = []
    if quant_act_modules:
        def pre_hook(_mod, args):
            return (quantize_activations_dynamic_token(args[0]),) + tuple(args[1:])
        for name in quant_act_modules:
            handles.append(modules[name].register_forward_pre_hook(pre_hook))
    ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    try:
        with torch.no_grad():
            gen = model.generate(
                input_ids=ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
    finally:
        for h in handles:
            h.remove()
    new_ids = gen[0, ids.shape[1]:].tolist()
    return {
        "prompt": prompt,
        "text": tokenizer.decode(new_ids, skip_special_tokens=True),
        "token_ids": new_ids,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    t_start = time.time()
    torch.manual_seed(0)
    torch.set_num_threads(min(16, torch.get_num_threads() or 16))
    print(f"[env] torch={torch.__version__} threads={torch.get_num_threads()} "
          f"dtype={DTYPE} device=cpu", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=DTYPE)
    model.eval()

    specs = linear_specs()
    modules = dict(model.named_modules())
    n_lin = sum(1 for _, m in model.named_modules() if isinstance(m, torch.nn.Linear))
    quant_numel = sum(int(modules[n].weight.numel()) for _, _, _, ns in specs for n in ns)
    embed_numel = int(model.model.embed_tokens.weight.numel())
    print(f"[load] {sum(p.numel() for p in model.parameters())/1e6:.1f}M params | "
          f"torch Linear={n_lin} (210 block + lm_head) | quantized=120 "
          f"({quant_numel/1e6:.2f}M params) | tied embed/lm_head="
          f"{embed_numel/1e6:.2f}M", flush=True)

    enc = tok(TEXT, return_tensors="pt")
    input_ids = enc["input_ids"]
    print(f"[text] {input_ids.shape[1]} tokens", flush=True)

    # ---- weights ----
    t0 = time.time()
    (originals, quantized, quantized_int4, weight_records,
     uniform_rels, int4_rels) = build_quantized_weights(model, specs)
    all_act_names = [n for _, _, _, ns in specs for n in ns]
    print(f"[quant] 120 fused modules quantized in {time.time()-t0:.2f}s", flush=True)

    # ---- baseline ----
    t0 = time.time()
    base_hidden, base_logits = capture_forward(model, input_ids)
    base_gen = greedy_generate(model, tok, GENERATION_PROMPT)
    print(f"[baseline] forward {time.time()-t0:.2f}s | greedy={base_gen['text'][:64]!r}", flush=True)
    base_meta = [{"layer": i,
                  "l2_norm": float(base_hidden[i].norm(dim=-1).mean().item()),
                  "max_abs": float(base_hidden[i].abs().max().item())}
                 for i in range(N_LAYERS)]

    modes = {}
    sweep_defs = [
        ("all_fp8", dict()),
        ("keep_down_bf16", dict(keep_types=("down",))),
        ("keep_qkv_bf16", dict(keep_types=("qkv",))),
        ("keep_o_bf16", dict(keep_types=("o",))),
        ("keep_gate_up_bf16", dict(keep_types=("gate_up",))),
        ("keep_first_last_bf16", dict(keep_layers=(0, N_LAYERS - 1))),
        ("only_down_fp8", dict(keep_types=("qkv", "o", "gate_up"))),
        ("only_attn_fp8", dict(keep_types=("gate_up", "down"))),
    ]

    mode_defs = [
        ("weight_only", "fp8", False),   # weights FP8, bf16 activations
        ("only_act", None, True),        # bf16 weights, dynamic per-token act quant
        ("w8a8", "fp8", True),           # production-like: both
        ("w4a16", "int4", False),        # INT4 group-64 weights, bf16 activations
    ]

    for mode, weight_kind, quant_a in mode_defs:
        t0 = time.time()
        restore_weights(model, originals)
        apply_config(model, specs, originals, quantized,
                     keep_types=() if weight_kind else ("qkv", "o", "gate_up", "down"),
                     weight_kind=weight_kind or "fp8",
                     quantized_int4=quantized_int4)
        act_names = all_act_names if quant_a else None
        hidden, logits = capture_forward(model, input_ids, quant_act_modules=act_names)
        drift = layer_drift(base_hidden, hidden)
        lm = logits_metrics(base_logits, logits)
        gen = greedy_generate(model, tok, GENERATION_PROMPT, quant_act_modules=act_names)
        modes[mode] = {
            "weights": {"fp8": "fp8 per-tensor", "int4": "int4 group64",
                        None: "bf16"}[weight_kind],
            "activation_quant": "dynamic per-token E4M3" if quant_a else "none (bf16)",
            "layer_drift": drift,
            "logits": lm,
            "greedy": gen,
        }
        ref_ids = base_gen["token_ids"]
        new_ids = gen["token_ids"]
        first_diff = next((i for i, (a, b) in enumerate(zip(ref_ids, new_ids)) if a != b),
                          min(len(ref_ids), len(new_ids))
                          if len(ref_ids) != len(new_ids) else None)
        modes[mode]["greedy"]["first_diff_vs_baseline"] = first_diff
        modes[mode]["greedy"]["token_match_rate"] = (
            sum(1 for a, b in zip(ref_ids, new_ids) if a == b) / max(1, len(ref_ids)))
        print(f"[{mode}] KL={lm['kl_mean']:.4e} symKL={lm['kl_symmetric_mean']:.4e} "
              f"top1={lm['top1_agree']*100:.2f}% top5={lm['top5_overlap']:.3f} "
              f"logit_rel_err={lm['logit_rel_err']*100:.2f}% "
              f"final-layer rel_err={drift[-1]['rel_err']*100:.2f}% | "
              f"greedy={gen['text'][:44]!r} ({time.time()-t0:.1f}s)", flush=True)

    # ---- mixed-precision sweeps in both activation modes ----
    for mode, use_act in (("weight_only", False), ("w8a8", True)):
        act_names = all_act_names if use_act else None
        ref_kl = modes[mode]["logits"]["kl_mean"]
        rows = []
        for name, kw in sweep_defs:
            t0 = time.time()
            restore_weights(model, originals)
            kept = apply_config(model, specs, originals, quantized,
                                keep_layers=kw.get("keep_layers", ()),
                                keep_types=kw.get("keep_types", ()))
            hidden, logits = capture_forward(model, input_ids, quant_act_modules=act_names)
            lm = logits_metrics(base_logits, logits)
            d = layer_drift(base_hidden, hidden)
            rows.append({
                "name": name,
                "keep_layers": list(kw.get("keep_layers", ())),
                "keep_types": list(kw.get("keep_types", ())),
                "kept_bf16_modules": kept,
                "quantized_modules": 120 - kept,
                "kl_mean": lm["kl_mean"],
                "kl_reduction_pct": (ref_kl - lm["kl_mean"]) / ref_kl * 100 if ref_kl else 0.0,
                "top1_agree": lm["top1_agree"],
                "top5_overlap": lm["top5_overlap"],
                "layer_rel_err_mean": sum(x["rel_err"] for x in d) / len(d),
                "layer_cos_mean": sum(x["cos"] for x in d) / len(d),
                "layer_rel_err": [round(x["rel_err"], 6) for x in d],
                "seconds": round(time.time() - t0, 2),
            })
            print(f"[sweep:{mode}] {name:24s} kept={kept:3d}/120 KL={lm['kl_mean']:.4e} "
                  f"({rows[-1]['kl_reduction_pct']:5.1f}% better) "
                  f"top1={lm['top1_agree']*100:6.2f}%", flush=True)
        modes[mode]["sweeps"] = rows

    # ---- per-layer leave-one-out in production-like W8A8 mode ----
    t0 = time.time()
    ref = modes["w8a8"]
    ref_kl = ref["logits"]["kl_mean"]
    ref_sym = ref["logits"]["kl_symmetric_mean"]
    ref_lre = ref["logits"]["logit_rel_err"]
    ref_mean = sum(x["rel_err"] for x in ref["layer_drift"]) / N_LAYERS
    loo = []
    for layer in range(N_LAYERS):
        restore_weights(model, originals)
        # keep this layer's 4 modules bf16 (and therefore no act quant on them)
        apply_config(model, specs, originals, quantized, keep_layers=(layer,))
        kept_names = {n for _, _, li, ns in specs if li == layer for n in ns}
        act_names = [n for n in all_act_names if n not in kept_names]
        hidden, logits = capture_forward(model, input_ids, quant_act_modules=act_names)
        lm = logits_metrics(base_logits, logits)
        d = layer_drift(base_hidden, hidden)
        loo.append({
            "layer": layer,
            "kept_bf16_modules": 4,
            "kl_mean": lm["kl_mean"],
            "kl_reduction_pct": (ref_kl - lm["kl_mean"]) / ref_kl * 100 if ref_kl else 0.0,
            "kl_symmetric_mean": lm["kl_symmetric_mean"],
            "kl_symmetric_reduction_pct": (ref_sym - lm["kl_symmetric_mean"]) / ref_sym * 100
                                          if ref_sym else 0.0,
            "logit_rel_err": lm["logit_rel_err"],
            "logit_rel_err_reduction_pct": (ref_lre - lm["logit_rel_err"]) / ref_lre * 100
                                           if ref_lre else 0.0,
            "top1_agree": lm["top1_agree"],
            "top5_overlap": lm["top5_overlap"],
            "layer_rel_err_mean": sum(x["rel_err"] for x in d) / len(d),
        })
        if layer % 5 == 0:
            print(f"[loo] layer {layer:2d} done ({time.time()-t0:.1f}s)", flush=True)
    print(f"[loo] 30 layer leave-one-out runs in {time.time()-t0:.1f}s", flush=True)

    loo_rank = sorted(range(N_LAYERS), key=lambda i: -loo[i]["kl_reduction_pct"])

    # ---- measured benefit of keeping the top-k LOO layers bf16 ----
    loo_topk = []
    for k in (3, 5, 10):
        t0 = time.time()
        kept_layers = tuple(loo_rank[:k])
        restore_weights(model, originals)
        kept = apply_config(model, specs, originals, quantized, keep_layers=kept_layers)
        kept_names = {n for _, _, li, ns in specs if li in kept_layers for n in ns}
        act_names = [n for n in all_act_names if n not in kept_names]
        hidden, logits = capture_forward(model, input_ids, quant_act_modules=act_names)
        lm = logits_metrics(base_logits, logits)
        d = layer_drift(base_hidden, hidden)
        loo_topk.append({
            "name": f"keep_top{k}_loo_layers_bf16",
            "layers": list(kept_layers),
            "kept_bf16_modules": kept,
            "quantized_modules": 120 - kept,
            "kl_mean": lm["kl_mean"],
            "kl_reduction_pct": (ref_kl - lm["kl_mean"]) / ref_kl * 100 if ref_kl else 0.0,
            "top1_agree": lm["top1_agree"],
            "top5_overlap": lm["top5_overlap"],
            "layer_rel_err_mean": sum(x["rel_err"] for x in d) / len(d),
            "seconds": round(time.time() - t0, 2),
        })
        print(f"[loo-topk] top{k} layers {list(kept_layers)} -> {kept}/120 modules bf16, "
              f"KL={lm['kl_mean']:.4e} ({loo_topk[-1]['kl_reduction_pct']:5.1f}% better) "
              f"top1={lm['top1_agree']*100:.2f}%", flush=True)

    restore_weights(model, originals)

    # ---- sanity: restore ----
    _, check_logits = capture_forward(model, input_ids, capture_layers=False)
    restore_err = float((check_logits - base_logits).abs().max().item())
    print(f"[restore] max |logit diff| after restore = {restore_err:.2e}", flush=True)

    # ---- aggregate weight errors ----
    by_type: dict[str, dict] = {}
    for r in weight_records:
        t = by_type.setdefault(r["module"], {"numel": 0, "rel_err": [], "cos": []})
        t["numel"] += r["numel"]
        t["rel_err"].append(r["rel_err"])
        t["cos"].append(r["cos"])
    by_type_out = {
        k: {"numel": t["numel"],
            "rel_err": sum(t["rel_err"]) / len(t["rel_err"]),
            "rel_err_min": min(t["rel_err"]), "rel_err_max": max(t["rel_err"]),
            "cos": sum(t["cos"]) / len(t["cos"]), "cos_min": min(t["cos"])}
        for k, t in by_type.items()
    }
    layer_weight = []
    for i in range(N_LAYERS):
        recs = [r for r in weight_records if r["layer"] == i]
        layer_weight.append({
            "layer": i,
            "rel_err": sum(r["rel_err"] for r in recs) / len(recs),
            "cos": sum(r["cos"] for r in recs) / len(recs),
            "modules": {r["module"]: r["rel_err"] for r in recs},
        })
    all_weight_rel = [r["rel_err"] for r in weight_records]
    e4m3_mean = sum(all_weight_rel) / len(all_weight_rel)
    round_mean = sum(uniform_rels) / len(uniform_rels)

    # ---- rankings ----
    drift_rank = sorted(range(N_LAYERS),
                        key=lambda i: modes["w8a8"]["layer_drift"][i]["rel_err"],
                        reverse=True)
    drift_score = [modes["w8a8"]["layer_drift"][i]["rel_err"] for i in range(N_LAYERS)]
    loo_score = [-loo[i]["kl_reduction_pct"] for i in range(N_LAYERS)]
    loo_score_sym = [-loo[i]["kl_symmetric_reduction_pct"] for i in range(N_LAYERS)]
    loo_score_lre = [-loo[i]["logit_rel_err_reduction_pct"] for i in range(N_LAYERS)]
    rho = spearman(drift_score, loo_score)
    rho_sym = spearman(drift_score, loo_score_sym)
    rho_lre = spearman(drift_score, loo_score_lre)

    by_layer_lookup = {i: modes["w8a8"]["layer_drift"][i] for i in range(N_LAYERS)}
    loo_lookup = {x["layer"]: x for x in loo}
    top10_drift = [{
        "rank": r + 1,
        "layer": i,
        "rel_err": by_layer_lookup[i]["rel_err"],
        "cos": by_layer_lookup[i]["cos"],
        "loo_kl_reduction_pct": loo_lookup[i]["kl_reduction_pct"],
        "loo_symmetric_kl_reduction_pct": loo_lookup[i]["kl_symmetric_reduction_pct"],
        "loo_logit_rel_err_reduction_pct": loo_lookup[i]["logit_rel_err_reduction_pct"],
        "loo_rank": loo_rank.index(i) + 1,
    } for r, i in enumerate(drift_rank[:10])]
    top10_loo = [{
        "rank": r + 1,
        "layer": i,
        "loo_kl_reduction_pct": loo_lookup[i]["kl_reduction_pct"],
        "loo_symmetric_kl_reduction_pct": loo_lookup[i]["kl_symmetric_reduction_pct"],
        "loo_logit_rel_err_reduction_pct": loo_lookup[i]["logit_rel_err_reduction_pct"],
        "rel_err": by_layer_lookup[i]["rel_err"],
        "drift_rank": drift_rank.index(i) + 1,
    } for r, i in enumerate(loo_rank[:10])]

    # module type attribution from sweeps (w8a8)
    ref_mean_w8 = sum(x["rel_err"] for x in modes["w8a8"]["layer_drift"]) / N_LAYERS
    attribution = {}
    for s in modes["w8a8"]["sweeps"]:
        if s["name"].startswith("keep_") and s["name"].endswith("_bf16"):
            attribution[s["name"]] = {
                "kl_reduction_pct": s["kl_reduction_pct"],
                "layer_rel_err_before": ref_mean_w8,
                "layer_rel_err_after": s["layer_rel_err_mean"],
                "layer_rel_err_reduction_pct": (ref_mean_w8 - s["layer_rel_err_mean"]) / ref_mean_w8 * 100,
            }

    # KL concentration + decode the worst positions for the report
    klw = modes["w8a8"]["logits"]
    flat_ids = input_ids.flatten()
    for w in klw["worst_positions"]:
        pos = min(int(w["pos"]), int(flat_ids.numel()) - 1)
        w["token"] = tok.decode([int(flat_ids[pos])])
        w["context"] = tok.decode(flat_ids[max(0, pos - 4):pos + 1].tolist())
    kl_sorted = sorted(klw["kl_per_position"], reverse=True)
    total_kl = sum(kl_sorted) or 1.0
    for i, w in enumerate(klw["worst_positions"]):
        w["pct_of_total_kl"] = sum(kl_sorted[: i + 1]) / total_kl * 100
    concentration = {
        "top1_pct": kl_sorted[0] / total_kl * 100 if kl_sorted else 0.0,
        "top5_pct": sum(kl_sorted[:5]) / total_kl * 100,
        "top10_pct": sum(kl_sorted[:10]) / total_kl * 100,
        "median_position_kl": klw["kl_median"],
    }

    quantized_bytes_fp8 = quant_numel
    quantized_bytes_bf16 = quant_numel * 2
    quantized_bytes_int4 = quant_numel // 2
    embed_bytes = embed_numel * 2

    data = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": "WSL2 Ubuntu-24.04, CPU only (no GPU, no vLLM engine)",
        "script": "wsl-setup/quant_drift.py",
        "model": {
            "path": MODEL_DIR,
            "params": int(sum(p.numel() for p in model.parameters())),
            "num_layers": N_LAYERS,
            "hidden_size": int(model.config.hidden_size),
            "intermediate_size": int(model.config.intermediate_size),
            "num_attention_heads": int(model.config.num_attention_heads),
            "num_key_value_heads": int(model.config.num_key_value_heads),
            "head_dim": int(getattr(model.config, "head_dim", 0) or
                            model.config.hidden_size // model.config.num_attention_heads),
            "vocab_size": int(model.config.vocab_size),
            "tie_word_embeddings": bool(model.config.tie_word_embeddings),
            "source_dtype": "bfloat16",
            "analysis_dtype": "float32",
        },
        "text": {"prompt": TEXT, "tokens": int(input_ids.shape[1])},
        "method": {
            "weight_sim": "per-tensor scale = max_abs/448 -> torch.float8_e4m3fn "
                          "round-trip -> float32 (true E4M3 exponent rounding)",
            "rounding_scheme_note": "the naive clamp(round(x/scale)) formula is a "
                                     "uniform 897-level grid, not E4M3; measured "
                                     "side by side in weight_error",
            "fused_scales": "vLLM fuses q/k/v (qkv_proj) and gate/up (gate_up_proj); "
                            "one per-tensor scale per fused module is replicated",
            "activation_modes": {
                "weight_only": "weights FP8, activations bf16 (lower bound)",
                "only_act": "weights bf16, dynamic per-token E4M3 activation "
                            "quantization only (isolates the activation term)",
                "w8a8": "weights FP8 + dynamic per-token E4M3 activation quant, "
                        "matching Fp8PerTensorOnlineLinearMethod on Cutlass "
                        "(kFp8DynamicTokenSym); closest to production",
                "w4a16": "INT4 group-64 symmetric weight-only, bf16 activations "
                         "(llm-compressor / compressed-tensors W4A16 shape); "
                         "accuracy estimate for the W4A16 option",
            },
            "baseline": "original bf16 checkpoint loaded as float32 on CPU",
        },
        "coverage": {
            "torch_linear_modules": n_lin,
            "vllm_linear_modules_total": 122,
            "quantized_linear_modules": 120,
            "unquantized_linear_modules": ["model.embed_tokens", "lm_head"],
            "modules_per_layer": {"self_attn.qkv_proj": 30, "self_attn.o_proj": 30,
                                  "mlp.gate_up_proj": 30, "mlp.down_proj": 30},
            "quantized_params": quant_numel,
            "params_per_layer": quant_numel // N_LAYERS,
            "embedding_params": embed_numel,
            "weight_bytes_fp8": quantized_bytes_fp8,
            "weight_bytes_int4": quantized_bytes_int4,
            "weight_bytes_bf16": quantized_bytes_bf16,
            "embedding_bytes_bf16": embed_bytes,
            "linear_weight_compression_pct": (quantized_bytes_bf16 - quantized_bytes_fp8)
                                             / quantized_bytes_bf16 * 100,
            "model_total_bytes_bf16": quantized_bytes_bf16 + embed_bytes,
            "model_total_bytes_fp8": quantized_bytes_fp8 + embed_bytes,
            "model_total_bytes_int4": quantized_bytes_int4 + embed_bytes,
        },
        "weight_error": {
            "by_module_type": by_type_out,
            "by_layer": layer_weight,
            "all_rel_err_min": min(all_weight_rel),
            "all_rel_err_max": max(all_weight_rel),
            "e4m3_mean_rel_err": e4m3_mean,
            "uniform_round_variant_mean_rel_err": round_mean,
            "int4_group64_mean_rel_err": sum(int4_rels) / len(int4_rels),
            "records": weight_records,
        },
        "baseline_layer_stats": base_meta,
        "baseline_greedy": base_gen,
        "modes": modes,
        "kl_concentration": concentration,
        "layer_leave_one_out": loo,
        "loo_topk_sweeps": loo_topk,
        "sensitivity": {
            "drift_rank": [{"rank": r + 1, "layer": i,
                            "rel_err": by_layer_lookup[i]["rel_err"],
                            "cos": by_layer_lookup[i]["cos"]}
                           for r, i in enumerate(drift_rank)],
            "loo_benefit_rank": [{"rank": r + 1, "layer": i,
                                  "kl_reduction_pct": loo_lookup[i]["kl_reduction_pct"],
                                  "rel_err": by_layer_lookup[i]["rel_err"]}
                                 for r, i in enumerate(loo_rank)],
            "top10_drift": top10_drift,
            "top10_loo_benefit": top10_loo,
            "drift_vs_loo_spearman": {
                "kl": rho, "symmetric_kl": rho_sym, "logit_rel_err": rho_lre,
            },
            "module_attribution": attribution,
        },
        "sanity": {
            "restore_max_logit_diff": restore_err,
            "all_fp8_sweep_reproduces_mode": {
                mode: abs(next(s["kl_mean"] for s in modes[mode]["sweeps"]
                               if s["name"] == "all_fp8") - modes[mode]["logits"]["kl_mean"])
                for mode in ("weight_only", "w8a8")
            },
        },
        "runtime_seconds": round(time.time() - t_start, 2),
        "notes": [
            "FP8 weight simulation uses torch.float8_e4m3fn on CPU (true E4M3 "
            "rounding); the naive uniform round formula is reported separately.",
            "w8a8 mode is the closest CPU approximation of the deployed "
            "fp8_per_tensor_static + Cutlass W8A8 kernel (dynamic per-token "
            "activation scaling); it is still an approximation, not vLLM itself.",
            "RMSNorm / LayerNorm / embedding / lm_head are untouched by FP8 in "
            "vLLM; the tied lm_head shares the bf16 embedding parameter.",
        ],
    }

    OUT_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[done] wrote {OUT_PATH} ({OUT_PATH.stat().st_size/1024:.1f} KB) "
          f"in {time.time()-t_start:.1f}s", flush=True)

    # ---------------- headline numbers ----------------
    print("\n=== HEADLINE ===")
    print(f"weight rel err (E4M3, fused per-tensor): mean={e4m3_mean*100:.2f}% "
          f"range=[{min(all_weight_rel)*100:.2f}%, {max(all_weight_rel)*100:.2f}%] "
          f"| naive uniform-round variant: {round_mean*100:.2f}% | int4-g64: "
          f"{sum(int4_rels)/len(int4_rels)*100:.2f}%")
    for k, v in by_type_out.items():
        print(f"  {k:8s} rel_err={v['rel_err']*100:5.2f}% cos={v['cos']:.6f} "
              f"n={v['numel']/1e6:.2f}M")
    for mode in ("weight_only", "only_act", "w8a8", "w4a16"):
        m = modes[mode]
        lm = m["logits"]
        print(f"[{mode}] KL_mean={lm['kl_mean']:.4e} symKL={lm['kl_symmetric_mean']:.4e} "
              f"KL_p95={lm['kl_p95']:.4e} top1={lm['top1_agree']*100:.2f}% "
              f"top5={lm['top5_overlap']:.3f} logit_rel_err={lm['logit_rel_err']*100:.2f}%")
        print(f"  final hidden rel_err={m['layer_drift'][-1]['rel_err']*100:.2f}% "
              f"greedy={m['greedy']['text'][:70]!r}")
    print(f"KL concentration: top1 position={concentration['top1_pct']:.1f}% of total KL, "
          f"top5={concentration['top5_pct']:.1f}%, top10={concentration['top10_pct']:.1f}% "
          f"(of {klw['n_tokens']} positions)")
    print("top5 output-drift layers (w8a8): " + ", ".join(
        f"L{i}({by_layer_lookup[i]['rel_err']*100:.2f}%)" for i in drift_rank[:5]))
    print("top5 keep-bf16 benefit layers: " + ", ".join(
        f"L{i}(-{loo_lookup[i]['kl_reduction_pct']:.1f}%KL)" for i in loo_rank[:5]))
    print(f"drift-vs-benefit Spearman: KL={rho:.3f} symKL={rho_sym:.3f} "
          f"logit_rel_err={rho_lre:.3f}")
    print("loo top-k sweeps: " + ", ".join(
        f"{s['name'].split('_')[1]}={s['kl_reduction_pct']:.1f}%" for s in loo_topk))
    print(f"module attribution (KL reduction, keep type bf16): " + ", ".join(
        f"{k}={v['kl_reduction_pct']:.1f}%" for k, v in attribution.items()))
    print(f"greedy baseline: {base_gen['text']!r}")
    for mode in ("weight_only", "w8a8"):
        print(f"greedy {mode:11s}: {modes[mode]['greedy']['text']!r}")


if __name__ == "__main__":
    main()
