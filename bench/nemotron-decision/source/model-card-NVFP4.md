---
library_name: vllm
license: openmdw-1.1
base_model: nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16
base_model_relation: quantized
language:
- en
- multilingual
tags:
- nvidia
- nemotron-3.5
- decision-model
- classification
- structured-output
- nvfp4
- modelopt
- quantized
- pytorch
- sglang
- vllm
track_downloads: true
---

# NVIDIA-Nemotron-3.5-Decision-8B-NVFP4

<div align="center" style="line-height: 1; margin-bottom: 8px;">
  <a href="https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16" style="margin: 2px;">
    <img alt="NVIDIA Nemotron 3.5 Decision 8B BF16" src="https://img.shields.io/badge/8B-BF16-555555?style=for-the-badge&amp;logo=nvidia&amp;logoColor=white" style="display: inline-block; vertical-align: middle;"/>
  </a>
  <a href="https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4" style="margin: 2px;">
    <img alt="NVIDIA Nemotron 3.5 Decision 8B NVFP4" src="https://img.shields.io/badge/8B-NVFP4-76B900?style=for-the-badge&amp;logo=nvidia&amp;logoColor=white" style="display: inline-block; vertical-align: middle;"/>
  </a>
</div>

<div align="center" style="line-height: 1;">
  <a href="https://build.nvidia.com/nvidia/nemotron-3.5-decision-8b" target="_blank" style="margin: 2px;">
    <img alt="View Nemotron 3.5 Decision 8B in the NVIDIA API Catalog" src="https://img.shields.io/badge/NVIDIA_API_Catalog-View_model-426B00?logo=nvidia&amp;logoColor=76B900&amp;labelColor=303030" style="display: inline-block; vertical-align: middle;"/>
  </a>
  <a href="https://developer.nvidia.com/nemotron" target="_blank" style="margin: 2px;">
    <img alt="Homepage" src="https://img.shields.io/badge/🏠Nemotron%20Developer%20Page-Learn%20More%20Here!-536af5?color=76B900&amp;logoColor=white" style="display: inline-block; vertical-align: middle;"/>
  </a>
  <a href="https://discord.gg/9xpKQtVvrk" target="_blank" style="margin: 2px;">
    <img alt="Discord" src="https://img.shields.io/badge/Discord-NVIDIA%20AI%20Developer-7289da?logo=discord&logoColor=white&color=7289da" style="display: inline-block; vertical-align: middle;"/>
  </a>
</div>

<div align="center" style="line-height: 1;">
  <a href="https://openmdw.ai/license/1-1/" style="margin: 2px;">
    <img alt="License" src="https://img.shields.io/badge/License-OpenMDW--1.1-f5de53" style="display: inline-block; vertical-align: middle;"/>
  </a>
</div>

## Model Summary

| Property | Value |
| --- | --- |
| **Total Parameters** | 8.49B before quantization |
| **Architecture** | Ministral 3 dense Transformer with bidirectional attention |
| **Precision** | NVIDIA Model Optimizer (ModelOpt) mixed NVIDIA 4-bit floating-point (NVFP4) and 8-bit floating-point (FP8) with BFloat16 (BF16) embeddings, output head, and normalization weights |
| **Maximum Input Length** | 131,072 tokens (128K) per model read for all attention layouts, including state, instructions, candidate options, and template tokens. Serving limits can be lower. |
| **Inputs / Outputs** | Text or JSON inputs and structured JSON decisions |
| **Inference** | One forward pass per read. Each question has its own read by default. |
| **Deployment** | NVIDIA Blackwell GPUs for native 4-bit floating-point (FP4) execution, with approximately 7.09 GB (6.60 GiB) of weights plus inference overhead |
| **Best For** | Fast, specialized decisions, either as the end task (such as classification or triage) or as a step in a larger system (such as model and tool selection or gating). |
| **License** | [OpenMDW License Agreement, version 1.1](https://github.com/OpenMDW/OpenMDW/blob/main/1.1/LICENSE.OpenMDW-1.1) |

## Model Overview

**Model Developer:** NVIDIA Corporation

### What is Nemotron?

NVIDIA Nemotron™ is a family of open models with open weights, training data, and recipes, delivering leading efficiency and accuracy for building specialized AI agents.

## Description

NVIDIA Nemotron 3.5 Decision is a compact, open, post-trainable 8B decision model that makes fast, accurate choices for AI agents, so larger models handle only the steps that need them. Use it to select models and tools, review proposed actions, triage documents, tickets and alerts, and decide when to escalate to a larger model or a person.

It reads supplied evidence and returns choices, yes/no probabilities or rubric scores that your agent can act on. Post-train it on examples from your own workflows with open recipes, then evaluate performance on your workload.

Deploy on NVIDIA GPUs you control, on premises or in the cloud, independently or as a component in a larger agent workflow.

This checkpoint is a mixed-precision export of the
[BF16 decision model](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16).
ModelOpt quantization-aware distillation uses NVFP4 weights and activations for
139 decoder projections and FP8 for 99. The embeddings, output head, and
normalization weights use BF16. Start from the BF16 checkpoint for fine-tuning
(see the
[NeMo AutoModel Decision fine-tuning recipe](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/nemotron-3-5-decision))
or Transformers inference, then quantize and export the adapted BF16 model if
you need an NVFP4 deployment.

This model is ready for commercial or non-commercial use.

## Quick Start

Serve the [Hugging Face checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4)
on an NVIDIA Blackwell GPU with enough memory for the weights and inference
workload. Follow the [SGLang](#sglang-serving) or [vLLM](#vllm-serving) serving
instructions.

**Throughput versus accuracy:** Choose accuracy mode (the default), which reads each question on its own, or throughput mode, which answers several questions about the same state in one pass.

In throughput mode, the state is encoded once per shared read.
Because the state no longer attends to the questions, predictions can change
and accuracy can decrease depending on the task. Compare both layouts on your
workload, and refer to [Attention Layouts](#attention-layouts) for details and
read limits.

## License/Terms of Use

**Governing Download Terms:** Use of this checkpoint is governed by the
[OpenMDW License Agreement, version 1.1](https://github.com/OpenMDW/OpenMDW/blob/main/1.1/LICENSE.OpenMDW-1.1).
Retain the copyright and model-origin attributions from the
[checkpoint NOTICE](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4/blob/main/NOTICE).

**Additional Information:** The BF16 model was developed from
[Nemotron-Labs-Diffusion-8B](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B),
which is governed by the [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/).
The underlying [Ministral-3-8B-Instruct-2512-BF16 model](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16)
is governed by the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0.txt).

## Benchmarks

| Evaluation | Evaluated configuration | Score |
| --- | --- | ---: |
| [Artificial Analysis Decision Index v2.1](https://artificialanalysis.ai/evaluations/artificial-analysis-decision-index) | NVFP4, throughput mode, DeepInfra-hosted endpoint | 66 |
| [Decision Index 0.4.1](https://multimodalart-jev-decision-index.static.hf.space/index.html) — Full score | NVFP4, throughput mode, 1 × NVIDIA RTX PRO 6000 | 56.53 |

The leaderboard maintainers independently evaluated the NVFP4 checkpoint
in throughput mode (`state_sees_no_questions`), also called packed mode.
The two indexes use different scoring methods. Results may vary with
precision and attention layout.

### Artificial Analysis Decision Index v2.1

Artificial Analysis (AA) reported the following six component scores. The score
column shows index points. The other columns show the underlying metrics where
reported. Lower Brier scores indicate better probability estimates.

| Evaluation | Score | Accuracy or pass rate | Non-hallucination rate | Brier score |
| --- | ---: | --- | ---: | ---: |
| AA-Paperclip | 58 | 40% all-pass rate | — | 0.23 |
| EvalSafe-O\*NET-AA | 83 | 76% accuracy | — | 0.14 |
| When2Call | 95 | 95% accuracy | — | 0.04 |
| AA-Omniscience-Decision v1.1 | 57 | 11% accuracy | 95% | 0.27 |
| HLE-MultiChoice v1.1 | 48 | 0% accuracy | 90% | 0.18 |
| AA-Symmetry v1.1 | 75 | 48% all-pass permutation rate | — | — |

### Decision Index 0.4.1

The Hugging Face leaderboard maintainers evaluated the NVFP4 checkpoint in
throughput mode on one NVIDIA RTX PRO 6000 GPU. They excluded
one private new-domain test because of evidence of training-data overlap and
rescaled the remaining tests using the same reference models.

The Full score combines the two private scores after mapping them to the
public scale. The public index is reported separately. The leaderboard rounds
each displayed value independently.

| Component | Reported score before rescaling | Score on public scale | Weight in Full score |
| --- | ---: | ---: | ---: |
| Private tests of the same skills | 62.44 | 62.11 | 60% |
| Private tasks from new domains | 36.85 | 48.15 | 40% |
| Public index | — | 70.61 | 0% |

<details>
<summary>All 42 public Decision Index benchmark results</summary>

The public index covers five categories and adjusts for chance.
The individual task tables show each original metric multiplied by 100. The
[Decision Index methodology](https://multimodalart-jev-decision-index.static.hf.space/methodology.html)
describes how these scores are calculated.

**37 benchmarks in the public index**

| Category | Benchmark | Metric | Result (×100) |
| --- | --- | --- | ---: |
| Knowledge & Reasoning | MMLU-Pro | accuracy | 66.80 |
| Knowledge & Reasoning | GPQA Diamond | accuracy | 46.43 |
| Knowledge & Reasoning | GSM8K | accuracy (4- and 10-choice) | 79.68 |
| Knowledge & Reasoning | MuSR | accuracy | 90.29 |
| Knowledge & Reasoning | SATA-Bench | case exact accuracy | 40.12 |
| Knowledge & Reasoning | CRUXEval | accuracy | 88.25 |
| Knowledge & Reasoning | CLadder | accuracy | 96.56 |
| Knowledge & Reasoning | HLE | accuracy | 13.17 |
| Knowledge & Reasoning | BBH | accuracy | 94.50 |
| Knowledge & Reasoning | ChessBench | accuracy | 29.78 |
| Knowledge & Reasoning | WinoGrande | accuracy | 91.87 |
| Language Understanding | ContractNLI | macro-F1 | 82.44 |
| Language Understanding | ANLI | macro-F1 | 75.59 |
| Language Understanding | ACOS | per-review F1 | 57.65 |
| Language Understanding | FinEntity | macro-F1 | 91.69 |
| Language Understanding | iSarcasmEval | Sarcasm F1 · track A, English | 70.05 |
| Language Understanding | VAST | macro-F1 | 79.82 |
| Language Understanding | NLI4CT | macro-F1 | 83.13 |
| Language Understanding | HellaSwag | accuracy | 94.51 |
| Language Understanding | RAGTruth | F1 on hallucinated class | 80.31 |
| Retrieval & Classification | BRIGHT | nDCG@10 | 41.56 |
| Retrieval & Classification | Amazon ESCI | macro-F1 | 62.12 |
| Retrieval & Classification | BANKING77 | macro-F1 | 91.53 |
| Retrieval & Classification | CLINC150+OOS | macro-F1 | 96.68 |
| Retrieval & Classification | PhishNChips phishing decisions | accuracy | 98.80 |
| Retrieval & Classification | HoVer | accuracy | 85.22 |
| Tools & Automation | BFCL | case exact accuracy | 98.05 |
| Tools & Automation | ToolRet | nDCG@10 | 69.75 |
| Tools & Automation | API-Bank | accuracy | 92.32 |
| Tools & Automation | Home appliance simulator | case exact accuracy | 100.00 |
| Tools & Automation | When2Call | accuracy | 91.48 |
| Arts & Human Taste | BPoMP | accuracy | 96.72 |
| Arts & Human Taste | Humicroedit | accuracy | 63.28 |
| Arts & Human Taste | POP909-CL | accuracy | 81.15 |
| Arts & Human Taste | cfcolor | accuracy | 67.30 |
| Arts & Human Taste | Habermas Machine | accuracy | 62.17 |
| Arts & Human Taste | New Yorker | accuracy | 74.81 |

**Five additional benchmarks outside the public index**

The leaderboard flags two results for caution. SGD/SGD-X includes later dialogue
turns in the input, and the RouterBench prompt reveals the preferred route.

| Category | Benchmark | Metric | Result (×100) |
| --- | --- | --- | ---: |
| Knowledge & Reasoning | ARC-Easy | accuracy | 98.61 |
| Knowledge & Reasoning | ARC-Challenge | accuracy | 96.16 |
| Knowledge & Reasoning | MMLU | accuracy | 81.14 |
| Retrieval & Classification | SGD/SGD-X | macro-F1 | 69.81 |
| Tools & Automation | RouterBench | selected quality (quality objective) | 79.73 |

</details>

## Deployment Geography

Global

## Use Case

Developers use it in a system of models: Nemotron 3.5 Decision makes the frequent, bounded decisions in an agent workflow and hands complex cases to a larger model or a person.

* **Model routing:** Classify requests and choose among supplied models or search methods, including model selection for different task-complexity levels, escalation to a larger model, or keeping sensitive requests on a local GPU. Pair it with [NVIDIA NeMo Switchyard](https://nvidia-nemo.github.io/Switchyard/routing_algorithms/composite_routing/#decision-model-classifier), which can use a decision model such as Nemotron 3.5 Decision as the classifier that picks a model for each task.
* **Tool and skill selection:** Choose the tool, skill, agent or next action for each step from the options your application defines. Your application supplies or generates tool arguments and executes the selected action.
* **Security and policy checks:** Check incoming prompts for injection attempts and sensitive data, assess proposed tool calls, code changes or outputs against application-defined criteria before they run, and monitor agent behavior across a workflow. Its judgments can feed into existing guardrails; it does not replace dedicated safety or guardrail models. Your application applies thresholds and enforces allow, block or human-review outcomes.

Evaluate on NVIDIA GPUs, on premises or in the cloud, with control over
your model and data, independently or as a component in a larger
application workflow.

## Release Date

- **Hugging Face:** December 15, 2026 via [Hugging Face](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4).
- **NVIDIA API Catalog:** December 15, 2026 via [build.nvidia.com](https://build.nvidia.com/nvidia/nemotron-3.5-decision-8b).

## Reference(s)

- [BF16 decision model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)
- [NeMo AutoModel Decision fine-tuning recipe](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/nemotron-3-5-decision)
- [SGLang cookbook for Nemotron Decision](https://docs.sglang.io/cookbook/autoregressive/NVIDIA/Nemotron3.5-Decision)
- [Nemotron-Labs-Diffusion-8B model card](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B)
- [Ministral-3-8B-Instruct-2512-BF16 model card](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16)

## Model Architecture

- **Architecture Type:** Transformer
- **Network Architecture:** Other: Ministral 3 dense Transformer with bidirectional attention
- **Number of Model Parameters:** 8.49B (8.49 × 10⁹) before quantization
- **Quantized Source:** [NVIDIA-Nemotron-3.5-Decision-8B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)
- **Base Checkpoint:** [Nemotron-Labs-Diffusion-8B](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B)

## Model Design

A request supplies evidence in `state` and one or more named tasks in
`questions`. By default, the model reads the evidence separately for each task,
along with the task's instructions and any answer options. Attention is fully
bidirectional within each read. The model scores candidate
answers at its readout token in one forward pass per read.

### Attention Layouts

The checkpoint supports two attention layouts:

- **Accuracy mode (default)** (`state_sees_own_question`). Each read pairs
  the shared `state` with a single entry from `questions`.
- **Throughput mode** (`state_sees_no_questions`). Multiple questions share a
  single read with one copy of the state. The state attends only to itself. Each
  question attends to the state and its own block. Sharing the state can reduce
  repeated processing on long inputs and can change predictions, so compare both
  layouts on your workload.

```text
state_sees_own_question (default)      state_sees_no_questions

     S₁  Q₁  S₂  Q₂                         S   Q₁  Q₂
S₁   ■   ■   ·   ·                     S    ■   ·   ·
Q₁   ■   ■   ·   ·                     Q₁   ■   ■   ·
S₂   ·   ·   ■   ■                     Q₂   ■   ·   ■
Q₂   ·   ·   ■   ■

S = state   Q = question   ■ = row attends to column   · = blocked
```

The configured checkpoint limits (`decision.json`) are 131,072 tokens (128K) per
model read, up to 256 candidate options per `choice` or `score` question
(`labels`), up to 1,024 total candidate options summed across questions in a
shared-state model read, and 512 questions per request. In the default layout,
each read contains the state and one question (effectively up to 256 candidate
options per read); in `state_sees_no_questions`, the state and all question
blocks share one read, and all state, question, option, and template tokens
count against that read's limit. Inputs exceeding the active limit are rejected
rather than truncated. Serving runtimes and launch flags can impose lower limits
(for example, the SGLang example below configures `--context-length 32768
--max-prefill-tokens 32768` and the vLLM example configures `--max-model-len
32768 --max-num-batched-tokens 32768`).

## Input

- **Input Type(s):** Text
- **Input Format(s):** String or JSON
- **Input Parameters:** One-Dimensional (1D)
- **Other Properties Related to Input:** The `/v1/systemone` request contains `state` (plain text or structured JSON) and named `questions`. The configured maximum input length is 131,072 tokens (128K) per model read including state, instructions, candidate options, and template tokens; serving commands can set lower limits (such as 32,768 tokens in the SGLang and vLLM examples). Oversized requests are rejected rather than truncated.

## Output

- **Output Type(s):** Text
- **Output Format:** JSON
- **Output Parameters:** One-Dimensional (1D)
- **Other Properties Related to Output:** Choice (`"type": "choice"`) questions return a selected option and option probabilities. Boolean questions use `"type": "noul"` in requests and return the probability of true in `.noul` (vLLM responses also include `probabilities` and `confidence`). Ordered-score (`"type": "score"`) questions return an expected level index and level probabilities. Choice and score answers also include confidence values. Results are returned together without generated text or streaming.

Confidence is not a calibrated probability of correctness.

Our AI models are designed and/or optimized to run on NVIDIA GPU-accelerated systems. By leveraging NVIDIA's hardware (e.g. GPU cores) and software frameworks (e.g., CUDA libraries), the model achieves faster training and inference times compared to CPU-only solutions.

## Software Integration

**Runtime Engine(s):** SGLang, vLLM

**Framework:** PyTorch

**Supported Hardware Microarchitecture Compatibility:** NVIDIA Blackwell

**Supported Operating System(s):** Linux

SGLang serves text and JSON decisions through `/v1/systemone` and
`/v1/decisions`. It reads the mixed-precision layout and scales from the
checkpoint. For vLLM, use `vllm/vllm-openai:nemotron-3.5-decision-8b`
or a later build that includes `NemotronForDecision` support.

The integration of foundation and fine-tuned models into AI systems requires additional testing using use-case-specific data to ensure safe and effective deployment. Following the V-model methodology, iterative testing and validation at both unit and system levels are essential to mitigate risks, meet technical and functional requirements, and ensure compliance with safety and ethical standards before deployment.

## Quick Start Guide

### SGLang Serving

Use Docker on Linux with NVIDIA Container Toolkit and an NVIDIA Blackwell GPU for native FP4 inference.

```bash
docker run --rm --gpus all --shm-size=1g -p 127.0.0.1:30000:30000 \
  lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d \
  sglang serve \
  --model-path nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 \
  --host 0.0.0.0 --port 30000 \
  --context-length 32768 --max-prefill-tokens 32768
```

This example configures a 32,768-token context and prefill budget per read.
For longer reads, increase both `--context-length` and `--max-prefill-tokens`
up to 131,072 tokens if GPU memory permits.

After the server starts, send a request from another terminal.

```bash
curl --fail-with-body http://127.0.0.1:30000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
    "state": "The service is down and all users are affected.",
    "questions": {
      "urgent": {
        "type": "noul",
        "instructions": "Does the ticket need urgent attention?"
      }
    }
  }'
```

The response includes `model`, `answers`, and `usage`. Read the probability that
the ticket needs urgent attention from `answers.urgent.noul`.

For request fields and examples, see the [SGLang Decision API guide](https://docs.sglang.io/docs/supported-models/decision_models#nemotron-decision).
For GPU-specific settings, see the [SGLang Nemotron Decision cookbook](https://docs.sglang.io/cookbook/autoregressive/NVIDIA/Nemotron3.5-Decision).

### vLLM Serving

Use `vllm/vllm-openai:nemotron-3.5-decision-8b` or a
later vLLM build that includes `NemotronForDecision` support. Start the server
on a Docker host with an NVIDIA Blackwell GPU in one terminal:

```bash
docker run --rm --gpus all --shm-size=1g -p 127.0.0.1:8000:8000 \
  vllm/vllm-openai:nemotron-3.5-decision-8b \
  nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 32768 --max-num-batched-tokens 32768
```

After the server starts, send a decision request from another terminal:

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
    "state": {"ticket": "A customer requests a copy of their invoice."},
    "questions": {
      "team": {
        "type": "choice",
        "instructions": "Which team should handle this request?",
        "criteria": {
          "billing": "Invoice and payment requests",
          "operations": "Service availability issues"
        }
      }
    }
  }'
```

This example returns `billing` in `answers.team.choice`. Because vLLM reserves
one token for the readout step (`max_model_len - 1`), `--max-model-len 32768`
accepts up to 32,767 input tokens per model read. For longer reads, raise both
token limits to `desired_input_tokens + 1` (up to `131073` for full
131,072-token reads) if GPU memory permits. Each read must fit within one
scheduling step.

#### Selecting an Attention Layout in vLLM

The command above uses the checkpoint default (`state_sees_own_question`). To
change the server default to `state_sees_no_questions` (refer to
[Attention Layouts](#attention-layouts)), add
`--hf-overrides.decision_attention_layout state_sees_no_questions` to the
`docker run` command, or override per request via
`"read_kwargs": {"decision_attention_layout": "state_sees_no_questions"}`. vLLM
can split a shared-state request across reads when needed.

#### Batch-Invariant Scoring

To keep scores reproducible across repeated requests and varying batch sizes in
vLLM, pass `-e VLLM_BATCH_INVARIANT=1` to `docker run`. Enabling batch
invariance can reduce throughput or increase latency depending on GPU and
workload, so benchmark with your target hardware and concurrency. Batch
invariance controls numerical reproducibility across dynamic batching; it is
separate from the attention layout (`state_sees_own_question` versus
`state_sees_no_questions`), which changes what context each question can attend
to.

## Model Version(s)

- `NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` (v1.0)

BF16 and NVFP4 checkpoints at launch. NVFP4 is recommended on NVIDIA Blackwell GPUs; use BF16 on Hopper.

Other variants available:

- [nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) (full BFloat16 checkpoint for fine-tuning, Transformers, SGLang, and vLLM)

## Training, Testing, and Evaluation Datasets

### Training Dataset

**Data Modality:** Text

**Text Training Data Size:** 1 Billion to 10 Trillion Tokens

The token-size bucket is an estimate for BF16 decision post-training and
excludes base-model pretraining.

**Data Collection Method by Dataset:** Hybrid: Automated, Synthetic.

**Labeling Method by Dataset:** Hybrid: Automated, Manually-Labeled, Synthetic.

**Properties (Quantity, Dataset Descriptions, Sensor(s)):** BF16 decision
post-training uses more than 19 million decision-training rows drawn from NVIDIA
datasets, public datasets and reference corpora, and synthetic examples. It
includes English and multilingual text serialized as decision requests. Training
sets were decontaminated (exact and 13-gram matching, including near-duplicates)
against Decision Index v0.3, JevBench, and the Artificial Analysis Decision
Index before use. Refer to the
[BF16 training dataset description](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16#training-dataset).

#### NVFP4 Quantization and Distillation Data

The checkpoint uses 250 steps of quantization-aware distillation from the BF16
decision model. Quantization-aware distillation and calibration use a subset of
the BF16 decision post-training data mix described above.

### Testing Dataset

Not Applicable. No separate held-out testing dataset is used for this release;
reported benchmark evaluations are documented in
[Evaluation Dataset](#evaluation-dataset).

**Data Collection Method by Dataset:** Not Applicable

**Labeling Method by Dataset:** Not Applicable

**Properties (Quantity, Dataset Descriptions, Sensor(s)):** Not Applicable (no
separate held-out testing dataset is used for this release; no sensor input is
used by this text-only checkpoint).

### Evaluation Dataset

The reported results cover the Artificial Analysis Decision Index v2.1 and
Decision Index 0.4.1. During development, Decision Index v0.3 and JevBench
were used for checkpoint selection.

**Benchmark Score:** In throughput mode, the NVFP4 checkpoint scored 66 on the
Artificial Analysis Decision Index v2.1 and achieved a Full score of 56.53
on the Hugging Face Decision Index 0.4.1.
See [Benchmarks](#benchmarks) for the component scores and evaluation settings.

**Data Modality:** Text and JSON decision requests.

**Data Collection Method by Dataset:** Hybrid: Automated, Manually-Collected, Synthetic

**Labeling Method by Dataset:** Hybrid: Automated, Manually-Labeled, Synthetic

**Properties (Quantity, Dataset Descriptions, Sensor(s)):** The Artificial Analysis
Decision Index v2.1 includes six evaluations, with 1,500 documents in AA-Paperclip.
Decision Index 0.4.1 reports 42 public benchmarks and two private components.
The private components cover the same skills as the public benchmarks (60%)
and tasks from new domains (40%). All inputs are text and JSON decision requests
(no sensor input is used). Content spans public, private, and synthetic
benchmark cases covering document decisions and extraction, workplace
judgements, tool calling, knowledge and hallucination, reasoning, decision
invariance, classification, and structured records, predominantly in English
with multilingual subsets where included.

| Benchmark | Population and content | Split or coverage |
| --- | --- | --- |
| [Artificial Analysis Decision Index v2.1](https://artificialanalysis.ai/evaluations/artificial-analysis-decision-index) | 6 evaluations (AA-Paperclip 1,500 documents, EvalSafe-O*NET-AA, AA-Omniscience-Decision v1.1, HLE-MultiChoice v1.1, AA-Symmetry v1.1, When2Call) covering document decisions and extraction, workplace judgements, knowledge and hallucination, reasoning, decision invariance, and tool calling | Artificial Analysis evaluated NVFP4 in throughput mode through a DeepInfra-hosted endpoint across public and private test sets |
| [Decision Index 0.4.1](https://huggingface.co/spaces/multimodalart/jev-decision-index) | 37 public index benchmarks, five supplemental public benchmarks and private same-skills (60%) and private new-domains (40%) text/JSON decision suites equated onto a 0–100 scale | Hugging Face leaderboard maintainers evaluated NVFP4 in throughput mode on 1 × NVIDIA RTX PRO 6000 (one overlapping private new-domain test excluded and remaining private tests scaled onto the same reference distribution) |

## Inference

**Acceleration Engine:** PyTorch, SGLang, vLLM

**Test Hardware:** NVIDIA Blackwell RTX PRO 6000

**Hardware Requirements (GPU Architecture, Model):** NVIDIA Blackwell GPU
with FP4 Tensor Cores and sufficient memory for approximately 7.09 GB (6.60 GiB)
of weights plus inference overhead. Memory requirements vary with context length
and workload.

## Ethical Considerations

NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. Developers should work with their internal model team to ensure this model meets requirements for the relevant industry and use case and addresses unforeseen product misuse.

For more detailed information on ethical considerations for this model, please see the Model Card++ [Bias](./bias.md), [Explainability](./explainability.md), [Safety & Security](./safety.md), and [Privacy](./privacy.md) Subcards.

Please report model quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://www.nvidia.com/en-us/support/submit-security-vulnerability/).
