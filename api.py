import sqlite3
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from check_data import find_problems
from engine import Settings, breakdown, chase_list, load, score, summary
from load_data import DB_PATH, load_all

TODAY = "2026-12-15"
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Plan Readiness")


def clean(df):
    df = df.replace({np.nan: None})
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].dt.strftime("%Y-%m-%d")
    return df.to_dict(orient="records")


@lru_cache(maxsize=1)
def tables():
    if not DB_PATH.exists():
        load_all()
    with sqlite3.connect(DB_PATH) as conn:
        return load(conn)


@lru_cache(maxsize=32)
def cached(month, as_of, arrived=(), moved=()):
    settings = Settings(arrived=set(arrived), moved={k: pd.Timestamp(v) for k, v in moved})
    result = score(tables(), month, as_of, settings)
    result["chase"] = chase_list(tables(), result) if not arrived and not moved else None
    return result


def names():
    return tables()["products"].set_index("product_code").name.to_dict()


@app.get("/api/months")
def months():
    plan = tables()["production_plan"]
    out = []
    for m, g in plan.groupby(plan.build_date.dt.strftime("%Y-%m")):
        out.append({"month": m, "status": "draft" if (g.plan_status != "final").all() else "final"})
    return {"months": out, "today": TODAY}


@app.get("/api/month")
def month_view(month: str = "2026-12", as_of: str = TODAY):
    r = cached(month, as_of)
    t = tables()
    lines = r["lines"]
    days = breakdown(r, "build_date")
    orders = breakdown(r, "so_id").merge(t["sales_orders"][["so_id", "customer_id", "due_date"]], on="so_id")
    orders = orders.merge(t["customers"][["customer_id", "name"]], on="customer_id").rename(columns={"name": "customer"})
    products = breakdown(r, "fg_code")
    products["name"] = products.fg_code.map(names())
    built_value = (lines.built * lines.unit_price).sum()
    s = summary(r)
    s["built_value"] = int(round(built_value))
    s["snapshot_day"] = str(r["snapshot_day"].date())
    s["plan_status"] = "draft" if (lines.plan_status != "final").all() else "final"
    return {"summary": s, "days": clean(days), "orders": clean(orders.sort_values("value_at_risk", ascending=False)),
            "products": clean(products.sort_values("value_at_risk", ascending=False)),
            "chase": clean(r["chase"].head(5)), "flags": r["flags"]}


@app.get("/api/day")
def day_view(date: str, month: str = "2026-12", as_of: str = TODAY):
    r = cached(month, as_of)
    lines = r["lines"]
    lines = lines[lines.build_date == pd.Timestamp(date)].copy()
    return {"date": date, "lines": line_rows(lines)}


@app.get("/api/order")
def order_view(so_id: str, month: str = "2026-12", as_of: str = TODAY):
    r = cached(month, as_of)
    t = tables()
    so = t["sales_orders"].query("so_id == @so_id")
    if so.empty:
        raise HTTPException(404, "Order not found")
    lines = r["lines"][r["lines"].so_id == so_id].copy()
    cust = t["customers"].set_index("customer_id").name.get(so.customer_id.iloc[0])
    return {"so_id": so_id, "customer": cust, "due_date": str(so.due_date.iloc[0].date()),
            "status": so.status.iloc[0], "lines": line_rows(lines)}


@app.get("/api/product")
def product_view(fg_code: str, month: str = "2026-12", as_of: str = TODAY):
    r = cached(month, as_of)
    lines = r["lines"][r["lines"].fg_code == fg_code].copy()
    return {"fg_code": fg_code, "name": names().get(fg_code, fg_code), "lines": line_rows(lines)}


def line_rows(lines):
    n = names()
    lines["product"] = lines.fg_code.map(n)
    lines["weakest_part_name"] = lines.weakest_part.map(n)
    lines["value_at_risk"] = lines.value - lines.ready_value
    cols = ["plan_line_id", "build_date", "so_id", "fg_code", "product", "planned_qty", "built", "expected_units",
            "readiness", "value", "ready_value", "value_at_risk", "weakest_part", "weakest_part_name", "pending_bom"]
    return clean(lines.sort_values(["build_date", "value_at_risk"], ascending=[True, False])[cols])


@app.get("/api/line")
def line_view(plan_line_id: str, month: str = "2026-12", as_of: str = TODAY):
    r = cached(month, as_of)
    t = tables()
    line = r["lines"][r["lines"].plan_line_id == plan_line_id]
    if line.empty:
        raise HTTPException(404, "Build not found")
    parts = r["parts"][r["parts"].plan_line_id == plan_line_id].copy()
    parts["part_name"] = parts.rm_code.map(names())
    po = t["purchase_orders"].set_index("po_id")
    vendors = t["vendors"].set_index("vendor_id").name
    parts["po_id"] = [s if s in po.index else "" for s in parts.source]
    parts["vendor"] = [vendors.get(po.at[p, "vendor_id"]) if p else "" for p in parts.po_id]
    parts = parts.sort_values(["chance", "rm_code"])
    row = line_rows(line.copy())[0]
    return {"line": row, "parts": clean(parts[["rm_code", "part_name", "units", "stage", "chance", "po_id", "vendor",
                                                 "ref", "source", "no_stock_record"]])}


@app.get("/api/po/{po_id}")
def po_view(po_id: str, as_of: str = TODAY):
    t = tables()
    po = t["purchase_orders"].query("po_id == @po_id")
    if po.empty:
        raise HTTPException(404, "PO not found")
    p = po.iloc[0]
    vendor = t["vendors"].query("vendor_id == @p.vendor_id").iloc[0]
    people = t["people"].set_index("person_id").name
    as_of_ts = pd.Timestamp(as_of)
    lines = t["purchase_order_lines"].query("po_id == @po_id").copy()
    rc = t["receipts"][t["receipts"].grn_date < as_of_ts]
    lines["received"] = lines.po_line_id.map(rc.groupby("po_line_id").qty.sum()).fillna(0)
    lines["part_name"] = lines.rm_code.map(names())
    lines["days_late"] = [(as_of_ts - d).days if r < q else None for d, r, q in
                          zip(lines.promised_date, lines.received, lines.qty)]
    approved = pd.notna(p.approved_at) and p.approved_at < as_of_ts
    return {"po_id": po_id, "so_id": p.so_id, "buyer": people.get(p.buyer_id), "created": str(p.created_at.date()),
            "approved": str(p.approved_at.date()) if approved else None, "currency": p.currency,
            "vendor": supplier_record(vendor.vendor_id, as_of_ts),
            "lines": clean(lines[["po_line_id", "rm_code", "part_name", "qty", "received", "promised_date", "days_late"]])}


def supplier_record(vendor_id, as_of):
    t = tables()
    v = t["vendors"].query("vendor_id == @vendor_id").iloc[0]
    lines = t["purchase_order_lines"].merge(t["purchase_orders"], on="po_id").query("vendor_id == @vendor_id")
    rc = t["receipts"][t["receipts"].grn_date < as_of].merge(lines, on="po_line_id")
    delay = (rc.grn_date - rc.promised_date).dt.days
    return {"vendor_id": vendor_id, "name": v["name"], "country": v.country, "lane": v.lane,
            "deliveries": int(len(rc)), "on_time_pct": round(100 * float((delay <= 0).mean()), 0) if len(rc) else None,
            "typical_days_late": int(delay.median()) if len(rc) else None,
            "worst_days_late": int(delay.max()) if len(rc) else None}


@app.get("/api/supplier/{vendor_id}")
def supplier_view(vendor_id: str, as_of: str = TODAY):
    return supplier_record(vendor_id, pd.Timestamp(as_of))


@app.get("/api/chase")
def chase(month: str = "2026-12", as_of: str = TODAY, owner: str = ""):
    c = cached(month, as_of)["chase"]
    if owner:
        c = c[c.owner == owner]
    return {"items": clean(c)}


class WhatIf(BaseModel):
    month: str = "2026-12"
    as_of: str = TODAY
    arrived: list[str] = []
    moved: dict[str, str] = {}


@app.post("/api/whatif")
def what_if(w: WhatIf):
    before = summary(cached(w.month, w.as_of))
    after = summary(cached(w.month, w.as_of, tuple(sorted(w.arrived)), tuple(sorted(w.moved.items()))))
    return {"before": before, "after": after}


@app.get("/api/data-issues")
def data_issues(month: str = "2026-12", as_of: str = TODAY):
    with sqlite3.connect(DB_PATH) as conn:
        found = find_problems(conn)
    return {"problems": clean(found), "score_flags": cached(month, as_of)["flags"]}


@app.get("/api/inbox")
def inbox():
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql("SELECT * FROM value_chain_inbox", conn)
    for c in ["so_value", "value_at_risk", "planned_qty", "qty_needed", "qty_usable", "days_in_stage"]:
        df[c] = pd.to_numeric(df[c].replace("", None))
    return {"rows": clean(df)}


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")
