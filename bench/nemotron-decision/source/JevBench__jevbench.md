---
license: apache-2.0
language:
- en
- zh
pretty_name: JevBench
size_categories:
- 1K<n<10K
task_categories:
- text-classification
tags:
- benchmark
- evaluation
- metamorphic-testing
- consistency
- probabilistic-coherence
- calibration
- synthetic
configs:
- config_name: questions
  default: true
  data_files:
  - split: test
    path: data/questions.jsonl
- config_name: cases
  data_files:
  - split: test
    path: data/cases.jsonl
- config_name: rewrites
  data_files:
  - split: test
    path: data/rewrites.jsonl
- config_name: leaderboard
  data_files:
  - split: test
    path: data/leaderboard.jsonl
---

# JevBench

**Metamorphic coherence testing for typed probabilistic decision models.**

[Technical report](https://www.alphaxiv.org/abs/2610.jevbench-metamorphic-coherence-testing) ·
[Code (`pip install jevbench`)](https://github.com/JevBench/jevbench) ·
[Leaderboard](https://jevbench.github.io)

Typed probabilistic decision models answer questions about a fixed input with probability distributions over
declared answers: yes or no (a *Noul*), one of several options (a *Choice*), or a level on an ordered scale (a
*Score*). JevBench asks whether those probabilities stay coherent when a question is reworded, negated or logically
combined with others, offered a different set of options, or asked together with other questions. It defines
50 metamorphic relations, each a single law of probability or choice, in five dimensions (representation, batch
independence, probability measure, logical order, choice-set conditioning). Every test edits only the question side,
never the input, and every test is frozen in advance, so every model answers the same requests. No gold labels are
needed to score coherence; the gold answers here serve only the accuracy reported beside it.

This repository holds the benchmark data and every evaluation report behind the paper. The
[`jevbench`](https://github.com/JevBench/jevbench) package ships the same suites and runs them against any model.

## At a glance

| | |
|---|---|
| Cases | 240 synthetic English cases, 20 in each of 12 decision domains |
| Questions | 2,240: 1,341 Nouls, 615 Choices (four options), 284 Scores (four or five levels); 302 have an unknown gold answer |
| Relations | 50, in 5 dimensions |
| Suites | JevBench-240: 12,000 tests, 10,320 requests. JevBench-mini (reported): 1,200 tests, 1,248 requests, every one a JevBench-240 test |
| Rewrite bank | 823 natural rewrites used (paraphrases, option descriptions, Chinese translations, negations), out of 1,697 candidates |
| Reports | 21 openly released models and 4 reference models, on both suites, with every answer |

## Configurations

```python
from datasets import load_dataset

questions = load_dataset("JevBench/jevbench", "questions", split="test")    # one row per case and question
cases = load_dataset("JevBench/jevbench", "cases", split="test")            # one row per case
rewrites = load_dataset("JevBench/jevbench", "rewrites", split="test")      # the rewrite bank
leaderboard = load_dataset("JevBench/jevbench", "leaderboard", split="test")
```

- **questions**: `case_id`, `domain`, `question_key`, `type` (`noul`, `choice` or `score`), `instructions`,
  `options` (Choices: list of `id` and `description`), `levels` (Scores: the ordered levels), `gold` (`true`/`false`
  for a Noul, an option id or a level index, or `unknown` when the fact it needs is absent from the text), `state`
  (the text the question is about).
- **cases**: `case_id`, `domain`, `state`, `n_questions`, and as JSON strings the case's `questions`, `thresholds` and
  `hierarchies` (used by relations that sweep a threshold or coarsen options).
- **rewrites**: `kind`, `source`, `rewrite` (for `translate:zh`, both are JSON strings of the whole question), `accepted` (judge: two votes), `votes`, `audited` (second review),
  `used` (accepted and kept by the second review; the 823 rewrites the tests use).
- **leaderboard**: JevBench-mini scores of each model: `overall` with its 95% interval (`ci_low`, `ci_high`), the
  ranks the intervals allow (`rank_low`, `rank_high`), the five dimension scores, `accuracy`, `brier` and `log_loss`
  of its unchanged answers, and `overall_240` on JevBench-240. Reference models have `reference: true`.

## Files

```
suites/jevbench-240/   cases.jsonl, rewrites.jsonl, tests.jsonl.gz (frozen test plan), manifest.json (SHA-256 of each file)
suites/jevbench-mini/  tests.jsonl.gz, manifest.json
gold/gold.jsonl        gold answers, kept apart from the cases
results/               jevbench-mini/ and jevbench-240/: one report per model (.json.gz, every request and answer);
                       reference/: the four reference models; leaderboard.json, agreement.json, models.json, taxonomy.json
data/                  the flat tables of the configurations above
```

The suite files are byte-identical to those in `jevbench` 0.1.0; their hashes are in each `manifest.json`.

## Running the benchmark

The tests are frozen request plans, not single-question items: a test sends related requests and checks a law over
the answers. Use the package rather than the flat tables to evaluate a model:

```python
import jevbench as jb
model = jb.systemone(URL, model="my-model")   # any server implementing the interface, or a Python function
report = jb.evaluate(model)                   # JevBench-mini
print(report.table("dimension"))
```

A saved report from `results/` loads with `jb.Report.load(path)`, and every score can be recomputed from it.

## How the data were made

Cases are generated fact-first. For each domain, hand-written specifications give fact slots, scenario archetypes,
a question bank whose answers are rules over the facts, and text styles. A plan samples the facts and computes every
gold answer; gpt-oss-20b writes the text without seeing the questions; Llama-3.1-8B-Instruct, of another model family,
must recover every planned fact from the text, or the draft is rejected. The rewrite bank was generated and judged by
gpt-oss-20b and reviewed by a second model (Claude). An independent model (GPT-5.6 Sol) checked a sample: it agreed
with 85.4% of 48 gold answers, all 7 answer disagreements were judged natural vagueness, and 39 of 40 sampled
rewrites were valid. Details are in the technical report.

## Limitations

- The cases are synthetic and in English (with Chinese translations for one relation), in twelve business domains;
  they are not real traffic. Gold answers follow rules over planned facts and are as reliable as the verifier.
- Coherence is not correctness: a model that ignores its input and answers uniformly scores higher than every
  evaluated model. Read coherence beside accuracy and the Brier score.
- The test set is public. A model trained on it would no longer be measured fairly; the data generator in the package
  can produce new cases for a private evaluation.

The cases describe fictional people and organisations, contain no personal data, and were scanned for offensive
terms (none found).

## License

Apache-2.0, for the data and the reports. The cases were written by gpt-oss-20b (Apache-2.0) and checked by
Llama-3.1-8B-Instruct (Llama 3.1 Community License); no model weights are included.

## Citation

```bibtex
@misc{feng2026jevbench,
  title        = {{JevBench}: Metamorphic Coherence Testing for Typed Probabilistic Decision Models},
  author       = {Feng, Chen},
  year         = {2026},
  howpublished = {\url{https://www.alphaxiv.org/abs/2610.jevbench-metamorphic-coherence-testing}},
  note         = {Technical report, ML Lab, Queen's University Belfast},
  keywords     = {Computation and Language (cs.CL), Machine Learning (cs.LG), Benchmarking, Metamorphic Testing, Probabilistic Coherence, Typed Decision Models, Consistency Evaluation, Calibration}
}
```

Author: [Chen Feng](https://mrchenfeng.github.io/), [ML Lab](https://qub-ml.github.io/), Queen's University Belfast.
