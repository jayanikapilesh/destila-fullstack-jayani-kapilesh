import sqlite3

import pandas as pd

from load_data import DB_PATH


def read(conn, table):
    return pd.read_sql(f"SELECT * FROM {table}", conn)


def num(s):
    return pd.to_numeric(s, errors="coerce")


def find_problems(conn):
    po = read(conn, "purchase_orders")
    pol = read(conn, "purchase_order_lines")
    rc = read(conn, "receipts")
    qc = read(conn, "quality_checks")
    bom = read(conn, "bom")
    plan = read(conn, "production_plan")
    actuals = read(conn, "production_actuals")
    inv = read(conn, "inventory_snapshots")
    so = read(conn, "sales_orders")
    sol = read(conn, "sales_order_lines")

    problems = []

    def add(file, issue, rows, examples):
        problems.append({"file": file, "issue": issue, "rows": int(rows), "examples": ", ".join(map(str, examples[:5]))})

    dup = actuals[actuals.duplicated(keep=False)]
    add("production_actuals", "Exact duplicate build rows (same date, order, product, qty)",
        actuals.duplicated().sum(), (dup.build_date + " " + dup.so_id + " " + dup.fg_code).unique())

    dup = pol[pol.duplicated(keep=False)]
    add("purchase_order_lines", "Same PO line appears twice", pol.duplicated().sum(), dup.po_line_id.unique())

    m = po.approved_at == ""
    add("purchase_orders", "PO not approved yet (status draft, no approval date)", m.sum(), po[m].po_id)

    m = rc.gate_date == ""
    add("receipts", "Truck arrival (gate) date missing", m.sum(), rc[m].receipt_id)

    m = (rc.gate_date != "") & (rc.gate_date > rc.grn_date)
    add("receipts", "Stock booked in (GRN) before the truck arrived (gate)", m.sum(), rc[m].receipt_id)

    m = ~rc.receipt_id.isin(qc.receipt_id)
    add("receipts", "Delivery with no quality check record", m.sum(), rc[m].receipt_id)

    line = pol.drop_duplicates("po_line_id")
    m = num(line.qty_received) > num(line.qty)
    add("purchase_order_lines", "More received than ordered", m.sum(), line[m].po_line_id)

    m = so.due_date < so.created_at.str[:10]
    add("sales_orders", "Due date is before the order was created", m.sum(), so[m].so_id)

    cancelled = so[so.status == "cancelled"].so_id
    m = plan.so_id.isin(cancelled)
    add("production_plan", "Plan lines for cancelled sales orders", m.sum(), plan[m].plan_line_id)

    so_keys = set(zip(sol.so_id, sol.fg_code))
    m = [k not in so_keys for k in zip(plan.so_id, plan.fg_code)]
    add("production_plan", "Planned product is not on that sales order", sum(m), plan[m].plan_line_id)

    m = bom.bom_status == "pending"
    add("bom", "Bill of materials not approved yet", m.sum(), bom[m].fg_code.unique())

    missing = sorted(set(bom.rm_code) - set(inv.rm_code))
    add("inventory_snapshots", "Part used in a BOM but never appears in any stock snapshot", len(missing), missing)

    planned = set(zip(plan.build_date, plan.so_id, plan.fg_code))
    built = actuals.drop_duplicates()
    m = [k not in planned for k in zip(built.build_date, built.so_id, built.fg_code)]
    add("production_actuals", "Built on a day it was not planned (early or late)", sum(m),
        (built[m].build_date + " " + built[m].so_id).unique())

    return pd.DataFrame(problems)


if __name__ == "__main__":
    with sqlite3.connect(DB_PATH) as conn:
        report = find_problems(conn)
    for _, p in report.iterrows():
        print(f"[{p.rows:>4}] {p.file}: {p.issue}")
        print(f"       e.g. {p.examples}\n")