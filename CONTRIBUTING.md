# Contributing

Thanks for helping improve House Rules.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

The test suite is offline by default. `conftest.py` sets `SAFETY_ONE_NO_DOTENV=1` so tests do not accidentally consume local provider credentials.

## Guidelines

- Open a pull request against the default branch; do not push directly to it.
- Keep evaluation claims tied to shipped receipts. Do not invent metrics, costs, latency, or training details.
- When changing evaluation or report code, update the relevant receipt summary or document why receipts are unchanged.
- Do not commit `.env` files, API keys, raw gated dataset downloads, generated run directories, or local absolute paths.
- Preserve the offline mock/test path where possible.
- Use `python demo/smoke.py` after changing demo server or cache behavior.

## Data and model provenance

Document source dataset licenses and transformations in `data/`. Do not publish rows from gated or non-shippable datasets. Model weights and provider services are governed by their own terms.
