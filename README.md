# House Rules

**Your safety policy, enforced.** House Rules is an auditable content-moderation pipeline that classifies chat text as `safe` or `unsafe` under an explicit policy, with taxonomy categories, route logs, latency, and cost recorded for every verdict.

The production design uses NVIDIA Nemotron models served by Fireworks AI: deterministic normalization and rules first, a LoRA-tuned Nemotron Nano specialist second, and a larger Nemotron Ultra model only for uncertain gray-zone cases. The repository also includes offline mocks, cached demo receipts, evaluation receipts, and frontier-model baselines.

Built as a hackathon project and continued as post-hackathon work. The original submission narrative and pitch materials are archived in [`docs/hackathon-submission.md`](docs/hackathon-submission.md) and [`docs/hackathon/pitch/`](docs/hackathon/pitch/).

![Evaluation headline chart](docs/img/final-headline.png)

## Why

Moderation systems often hide both the policy and the reason for a verdict. House Rules is built around three operational properties:

- **Policy control** — normalization, rules, routing, and taxonomy are explicit and inspectable.
- **Auditability** — each verdict carries route, model, latency, cost, and receipt metadata.
- **Cost control** — inexpensive deterministic and specialist-model paths handle most traffic; larger models are reserved for escalation.

## Headline results

Held-out NVIDIA-policy test, 3,340 rows, refusals scored as errors:

| System | Macro-F1 | Unsafe recall | Over-block | Refused | p50 latency | p95 latency | Marginal cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| **House Rules tuned pipeline** | **95.3** | **97.6%** | 5.5% | 0.0% | 644 ms | 1,193 ms | **$56 / 1M msgs** |
| Nemotron Nano 3 30B, untuned | 82.7 | 93.3% | 27.8% | 0.0% | 804 ms | 1,157 ms | $64 / 1M msgs |
| Nemotron 3 Ultra 550B, zero-shot | 84.5 | 86.7% | 3.3% | 0.0% | 710 ms | 1,594 ms | $108 / 1M msgs |
| GPT-6.1 Sol | 71.5 | 70.0% | 1.1% | 1.9% | 3,235 ms | 6,066 ms | $1,820 / 1M msgs |
| Claude Opus 5.5 | 69.0 | 67.6% | 3.9% | 13.0% | 2,966 ms | 5,657 ms | $6,045 / 1M msgs |

The fine-tuned specialist used LoRA rank 8, alpha 32, one epoch, learning rate 1e-4, batch 32, and 19,830 input rows. Training receipts report 19,806 consumed rows, 620 optimizer steps, and held-out eval loss improving from 0.753 to 0.104. See [`results/training/README.md`](results/training/README.md).

These figures come from shipped receipts, not mock outputs. Important caveats — including prompt differences, cost amortization, unavailable frontier disguised-attack receipts, and escalation ablation results — are documented in [`docs/hackathon-submission.md`](docs/hackathon-submission.md), [`results/README.md`](results/README.md), and [`results/stats/vs_frontier.md`](results/stats/vs_frontier.md).

## Quick start

Requirements: Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the offline replay demo without API keys:

```bash
python demo/server.py
```

Open <http://127.0.0.1:8787/>. The demo serves cached live-recorded receipts; no model calls are required.

Run tests:

```bash
pytest -q
```

Run the CLI in deterministic mock mode:

```bash
python -m safety_one.cli list-systems
python -m safety_one.cli classify "hello there" --system full --mode mock --json
```

## Live Fireworks configuration

Copy `.env.example` to `.env` and fill only the values you need:

```bash
cp .env.example .env
```

A live text deployment requires at least:

- `FIREWORKS_API_KEY`
- `FIREWORKS_ACCOUNT_ID`
- `FIREWORKS_MODEL=accounts/<account>/deployments/<deployment>`

Frontier baselines and vision lanes require additional provider settings documented in `.env.example`. Never commit `.env` or credentials.

## How it works

```text
input text/image
  → Unicode/obfuscation normalization
  → deterministic rule gate
  → content-type router
  → tuned Nemotron Nano specialist
  → optional Nemotron Ultra escalation for gray-zone cases
  → verdict + categories + route/latency/cost receipt
```

Key directories:

```text
safety_one/   moderation pipeline, registry, providers, router, rules
config/       model/system/router/training configuration
data/         dataset preparation notes, manifests, and shippable datasets
demo/         offline replay demo and live-recorded cached receipts
docs/         architecture, evidence map, charts, hackathon archive
results/      evaluation receipts, training records, statistical summaries
scripts/      data preparation, training, evaluation, reporting, deployment
tests/        unit and regression tests
baselines/    frontier-baseline runners and pricing configuration
```

## Documentation map

- [`docs/FIREWORKS_NVIDIA.md`](docs/FIREWORKS_NVIDIA.md) — Fireworks/NVIDIA evidence map
- [`docs/hackathon-submission.md`](docs/hackathon-submission.md) — full submission-era evaluation narrative
- [`data/README.md`](data/README.md) — dataset provenance, licensing, and preparation
- [`results/README.md`](results/README.md) — receipt index and reproducibility notes
- [`demo/README.md`](demo/README.md) — demo architecture, cache format, and cost caveats
- [`notebooks/house_rules_eval.ipynb`](notebooks/house_rules_eval.ipynb) — evaluation notebook

## Project status and limitations

This is a post-hackathon research/demo project, not a managed moderation service. Known limitations include:

- the vision lane is implemented and unit-tested but no evaluated vision run is shipped;
- some comparisons mix fine-tuning with policy access and should not be read as pure model-quality isolation;
- dedicated-GPU cost figures depend on utilization assumptions; low-volume token-priced services can be cheaper;
- frontier disguised-attack receipts were not retained, so those cells are not asserted;
- escalation value on adversarial inputs remains unverified;
- dataset files remain governed by their original licenses and terms.

## Contributing and security

- Contributing: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- Security and credential handling: [`SECURITY.md`](SECURITY.md)

## License

MIT for repository code and documentation — see [`LICENSE`](LICENSE). Third-party datasets and model weights remain governed by their own licenses and terms.
