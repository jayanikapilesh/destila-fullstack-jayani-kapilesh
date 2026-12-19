import sqlite3

import pandas as pd

from engine import Settings, load, score
from load_data import DB_PATH

VARIANTS = {
    "Our score (learned supplier delays, build day)": Settings(),
    "Trust supplier promised dates": Settings(learn_supplier_delays=False),
    "Allow builds any day in the month": Settings(deadline="month_end"),
    "Treat parts as independent gambles": Settings(combine="independent"),
    "Ignore restocked common parts": Settings(restocked_parts=False),
}


def actual_built(t, month, until, keep_duplicates=False):
    act = t["production_actuals_raw"] if keep_duplicates else t["production_actuals"]
    act = act[(act.build_date.dt.strftime("%Y-%m") == month) & (act.build_date <= until)]
    return act.groupby(["so_id", "fg_code"]).built_qty.sum()


def compare(t, month, as_of, until, settings, keep_duplicates=False):
    lines = score(t, month, as_of, settings)["lines"]
    lines = lines[lines.build_date <= until]
    g = lines.groupby(["so_id", "fg_code"]).agg(
        planned=("planned_qty", "sum"), value=("value", "sum"), expected=("expected_units", "sum"))
    built = actual_built(t, month, until, keep_duplicates).reindex(g.index).fillna(0)
    g["built"] = pd.concat([built, g.planned], axis=1).min(axis=1)
    g["predicted"] = g.expected / g.planned
    g["actual"] = g.built / g.planned
    predicted = 100 * (g.predicted * g.value).sum() / g.value.sum()
    actual = 100 * (g.actual * g.value).sum() / g.value.sum()
    error = (g.predicted - g.actual).abs().mean() * 100
    return round(predicted, 1), round(actual, 1), round(error, 1), g


def calibration(g):
    g = g.copy()
    g["band"] = pd.cut(g.predicted, [-0.01, 0.2, 0.4, 0.6, 0.8, 1.0],
                       labels=["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"])
    out = g.groupby("band", observed=True).agg(orders=("planned", "size"), planned=("planned", "sum"),
                                               expected=("expected", "sum"), built=("built", "sum"))
    out["predicted %"] = (100 * out.expected / out.planned).round(0)
    out["actually built %"] = (100 * out.built / out.planned).round(0)
    return out[["orders", "predicted %", "actually built %"]]


def run(t):
    rows = []
    for name, settings in VARIANTS.items():
        p, a, e, _ = compare(t, "2026-11", "2026-11-01", pd.Timestamp("2026-11-30"), settings)
        p2, a2, e2, _ = compare(t, "2026-12", "2026-12-01", pd.Timestamp("2026-12-14"), settings)
        rows.append({"version": name, "Nov predicted %": p, "Nov built %": a, "Nov avg error per order %": e,
                     "Dec 1-14 predicted %": p2, "Dec 1-14 built %": a2})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    with sqlite3.connect(DB_PATH) as conn:
        t = load(conn)
        t["production_actuals_raw"] = pd.read_sql("SELECT * FROM production_actuals", conn)
    raw = t["production_actuals_raw"]
    raw["build_date"] = pd.to_datetime(raw.build_date)
    raw["built_qty"] = pd.to_numeric(raw.built_qty)

    pd.set_option("display.width", 200)
    print("BACK-TEST: score as of 1 Nov vs what was built in November")
    print("(also as of 1 Dec vs what was built 1-14 Dec)\n")
    print(run(t).to_string(index=False))

    p, a, e, g = compare(t, "2026-11", "2026-11-01", pd.Timestamp("2026-11-30"), Settings())
    _, a_dup, _, _ = compare(t, "2026-11", "2026-11-01", pd.Timestamp("2026-11-30"), Settings(), keep_duplicates=True)
    print(f"\nIf the 44 duplicate build rows were real builds, November built would be {a_dup}% instead of {a}%.")
    print("\nCalibration (November, per order and product): when we said X%, how much got built?")
    print(calibration(g).to_string())