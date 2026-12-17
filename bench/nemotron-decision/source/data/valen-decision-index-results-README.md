---
license: apache-2.0
pretty_name: Valen Decision Index Results
tags:
  - evaluation
  - decision-index
  - valen
---

# Valen Decision Index results

## Latest: Valen-Decision-1.5 on Decision Index 0.4.1 public Text and Vision

| Model | Public Text | Public Vision |
|---|---:|---:|
| [Valen-Decision-1.5-0.8B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-0.8B) | 54.71 | 58.84 |
| [Valen-Decision-1.5-2B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-2B) | 61.89 | 70.54 |
| [Valen-Decision-1.5-4B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-4B) | 69.01 | 77.85 |
| [Valen-Decision-1.5-9B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-9B) | 70.61 | 79.93 |
| [Valen-Decision-1.5-27B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-27B) | 74.66 | 82.91 |

**[Results and per-size metrics](Valen-Decision-1.5-main16k/RESULTS.md)**

---

## Earlier: Valen 0.4.1 public Text and Vision

| Model | Public Text | Public Vision | Pinned model revision |
|---|---:|---:|---|
| [Valen-0.8B](https://huggingface.co/Valen-Team/Valen-0.8B) | 20.79 | 47.76 | [`3471bde5`](https://huggingface.co/Valen-Team/Valen-0.8B/tree/3471bde55167f8d0b16f70988e3a1f76efd79d60) |
| [Valen-2B](https://huggingface.co/Valen-Team/Valen-2B) | 26.95 | 56.44 | [`44b0a605`](https://huggingface.co/Valen-Team/Valen-2B/tree/44b0a60511e5f1fbeb25d1b943b9d065006ea2f4) |
| [Valen-4B](https://huggingface.co/Valen-Team/Valen-4B) | 38.68 | 62.52 | [`a94ffc42`](https://huggingface.co/Valen-Team/Valen-4B/tree/a94ffc427babf5c8959584ec8cd0cdd701487d6e) |

Each model completed the full 140,178-request text suite and 12,210-row vision
suite with no runtime errors. These are public indices only. The public suite
edition remains 0.3 under board release 0.4.1.

**[Results, exact source snapshots and reproduction](releases/0.4.1/README.md)** ·
**[Release manifest](releases/0.4.1/manifest.json)**

New artifacts live under `releases/0.4.1/{text,vision}/<model>/`. The root
`runs/`, `legacy/`, `provenance/`, `reproduction/` and `manifest.json` retain
the earlier submission unchanged.

---

## Earlier text-only submission (2026-10-16)

Full public text-suite results for Valen-0.8B, Valen-2B and Valen-4B,
evaluated on 2026-10-16 with the upstream Decision Index reproduction kit.
The primary submission is **edition 0.3**; the **0.2.1** results are supplementary
for comparison with the older CLEF snapshot. These are public-index measurements.
The leaderboard maintainers run the private components of the Full score and
measure official latency on their reference GPU.

## Results

Each primary run contains 140,178 requests, 140,177 successful predictions and one
Unsupported request; there are no remaining runtime errors. The same BRIGHT
request, `36:BRIGHT-retrieval:BRIGHT-retrieval:stackoverflow:70:chunk0`, contains
32,891 compiled tokens, exceeding the saved 32,768-token limit. It remains in the
denominator and counts as wrong. No inputs were truncated or options removed.

| Model | Public 0.3 | Public 0.2.1 | 0.3 mean ms/request | 0.3 median ms/request | Model revision |
| --- | ---: | ---: | ---: | ---: | --- |
| [Valen-0.8B](https://huggingface.co/Valen-Team/Valen-0.8B) | 20.71 | 20.92 | 116.37 | 89.56 | [`c2c481fc`](https://huggingface.co/Valen-Team/Valen-0.8B/tree/c2c481fcb319bd9ae834abc7c6373271710cf24e) |
| [Valen-2B](https://huggingface.co/Valen-Team/Valen-2B) | 27.20 | 27.28 | 119.04 | 91.55 | [`fb9205c2`](https://huggingface.co/Valen-Team/Valen-2B/tree/fb9205c2541abc97ce276670e66f79b78d9068fc) |
| [Valen-4B](https://huggingface.co/Valen-Team/Valen-4B) | 38.54 | 38.79 | 161.39 | 119.20 | [`22366059`](https://huggingface.co/Valen-Team/Valen-4B/tree/22366059194719ad8c4270567569e1d559491fa3) |

Latency is local to NVIDIA H200 workers. Each model used eight independent
single-GPU workers, with requests serialized within each worker and all questions
of one state processed together. It includes synchronized compilation, forward and
native answer conversion, excluding loading, warmup and queueing. It is not the
maintainers' RTX PRO 6000 latency measurement.

## Settings and model identity

- Native Qwen3.5 + Mixer decision head, shared-state execution, SDPA, temperature
  1.0, and the saved maximum length of 32,768. Every supplied option is scored.
- 0.8B and 2B are complete full-SFT releases: FP32 backbone parameters with BF16
  backbone autocast. 4B is the published merged-LoRA release: BF16 backbone
  parameters and BF16 autocast. The Mixer remains FP32.
- Local evaluation weights were hashed in full and matched to the pinned Hub
  revisions above. Configuration, tokenizer, templates and shipped inference
  files also match. Export completion/validation reports are excluded from this
  identity comparison; they are not inference inputs.
- Evaluation used Valen framework commit
  [`42a6a10e`](https://github.com/Liuziyu77/Valen/tree/42a6a10e127e9248a6d7824299551b78af9fcb97).
  The portable adapter is published at
  [`7b432422`](https://github.com/Liuziyu77/Valen/tree/7b432422c18428f519ba1970f716df8a5feb5f89).
  The `valen/` implementation tree is identical at those commits. The portable
  adapter adds Hub model resolution and explicit shared-state selection while
  retaining the tested rendering, loading and prediction path.
- The exact final engine used in the evaluation is archived in
  [`reproduction/valen_engine.py`](reproduction/valen_engine.py). Its module path in
  the original predictions is `valen_engine:ValenEngine`.
- Upstream runner, suites and scorers are pinned to
  [`f5a6e4fd`](https://github.com/apolinario/decision-index/tree/f5a6e4fd85fed05e77878dfc4966d0568bfb45ec).
  The official content hashes, exclusions and subset lists were verified.

## Artifacts and integrity

`runs/<model>/` contains `results.jsonl.gz`, `scores.json`, `index.json`,
`benchmark-summary.json`, `environment.json` and `status.json` for edition 0.3.
Edition 0.2.1 uses the same layout under `legacy/0.2.1/runs/<model>/` and has
150,317 requests per model. `manifest.json` records model/file fingerprints,
coverage, indices and original-result checksums. `provenance/` contains sanitized
worker environments, original worker statuses and frozen-suite checks.

The original run evaluated the union of the two editions once. Each exported file
selects exactly the request IDs of its official edition, preserving every retained
JSONL line byte for byte. No answer, probability, status or request timing was
edited. The upstream scorer was run again on each selected file: indices and all
per-benchmark scores exactly match the original scores. Its latency fields now
cover that edition's requests, rather than the union. Private local paths in
environment metadata are replaced with public references; measurements are kept.

The complete, untouched original merged union logs are also available at
`provenance/<model>/union-results.jsonl.gz`. Their uncompressed SHA256 values
match the original files; these provide a direct audit trail for the
edition-specific exports.

No source prompts, expected answers or source datasets are included. Results use
the upstream compact format. Check downloaded artifacts with:

```bash
sha256sum -c CHECKSUMS.sha256
```

## Reproduce

Install the published portable adapter:

```bash
git clone https://github.com/Liuziyu77/Valen.git
cd Valen
git checkout 7b432422c18428f519ba1970f716df8a5feb5f89
python -m pip install -e ".[decision-index]"
```

Prepare and verify the official frozen suite as described in the
[adapter guide](https://github.com/Liuziyu77/Valen/blob/7b432422c18428f519ba1970f716df8a5feb5f89/evaluation/decision_index/README.md).
For Valen-2B, run:

```bash
python -m evaluation.decision_index pipeline \
  --edition 0.3 --suite-dir data/decision-index/suite-0.3 \
  --engine evaluation.decision_index.engine:ValenEngine \
  --model Valen-Team/Valen-2B \
  --option revision=fb9205c2541abc97ce276670e66f79b78d9068fc \
  --option device=cuda --option attention=sdpa \
  --out output/decision-index/Valen-2B --compact
```

For another size, select its model ID and full revision from `manifest.json`.
To independently re-score the downloaded results, use the pinned upstream scorer:

```bash
python -m evaluation.decision_index score \
  --edition 0.3 --suite-dir data/decision-index/suite-0.3 \
  --results /path/to/Valen-Decision-Index-Results/runs/Valen-2B/results.jsonl.gz \
  --out output/decision-index/rescore-Valen-2B
```

For exact original-engine invocation, put `reproduction/` on `PYTHONPATH`, download
the matching model revision to a local directory, then use
`--engine valen_engine:ValenEngine --option model_path=<local-model-directory>`
with the same device/attention settings.

[Valen](https://github.com/Liuziyu77/Valen) ·
[Decision Index](https://github.com/apolinario/decision-index) ·
[Submission protocol](https://github.com/apolinario/decision-index#submitting-a-model-to-the-leaderboard)
