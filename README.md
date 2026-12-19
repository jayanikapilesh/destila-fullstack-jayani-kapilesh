# Plan Readiness Score

How much of this month's factory plan will really get built on time, and what to chase first to raise it.

## Run it

Put the `data/` folder from the take-home pack in this folder (it is not in the repo), then:

```
docker compose up
```

Open http://localhost:8000.

Without Docker (Python 3.12+):

```
python -m pip install -r requirements.txt
python load_data.py
python -m uvicorn api:app --port 8000
```

## Other commands

| Command | What it does |
|---|---|
| `python -m pytest` | Tests on the score maths |
| `python backtest.py` | Score as of 1 Nov vs what was built in November (and 1 Dec vs 1-14 Dec) |
| `python check_data.py` | Lists the data problems found |
| `python engine.py` | Prints the scores and the top of the chase list |

## Files

| File | Purpose |
|---|---|
| `load_data.py` | Loads every CSV into SQLite (`factory.db`) as-is |
| `check_data.py` | Finds data problems |
| `engine.py` | The score: supply per part, supplier delay history, chance per part, chase list, what-if |
| `backtest.py` | Back-test and comparison of score versions |
| `api.py` | FastAPI endpoints used by the screens |
| `static/index.html` | The screens (plain HTML + JavaScript) |
| `tests/` | Tests |

## The score in one paragraph

For every planned build, each part is matched first-come-first-served to stock in stores, then deliveries in quality check, then open POs. Each chunk gets a chance of being ready by the build day: 100% for stock, the quality pass rate for parts in inspection, and for open POs the share of that supplier's past deliveries that arrived within the time left, counting only deliveries that were at least as late as this PO already is. A unit can only be built when all its parts are there, so the weakest part decides. The month score is expected value built on time divided by planned value. The chase list ranks each fix by how much it would raise the score.
