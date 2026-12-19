import sqlite3
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from load_data import DB_PATH

PURCHASE_HEAD = "P07"
NPD_HEAD = "P11"
QUALITY_HEAD = "P13"
MIN_SAMPLES = 15
STUCK_CHANCE = 0.05
PENDING_BOM_CHANCE = 0.5


@dataclass
class Settings:
    combine: str = "weakest"
    deadline: str = "build_day"
    restocked_parts: bool = True
    learn_supplier_delays: bool = True
    arrived: set = field(default_factory=set)
    moved: dict = field(default_factory=dict)


def load(conn):
    t = {name: pd.read_sql(f"SELECT * FROM {name}", conn) for name in [
        "sales_orders", "sales_order_lines", "production_plan", "production_actuals", "products", "bom",
        "purchase_orders", "purchase_order_lines", "receipts", "quality_checks", "inventory_snapshots",
        "vendors", "people", "customers"]}
    t["purchase_order_lines"] = t["purchase_order_lines"].drop_duplicates()
    t["production_actuals"] = t["production_actuals"].drop_duplicates()
    for name, cols in {
        "production_plan": ["build_date"], "production_actuals": ["build_date"],
        "purchase_orders": ["created_at", "approved_at"], "purchase_order_lines": ["promised_date"],
        "receipts": ["grn_date"], "quality_checks": ["checked_at"], "inventory_snapshots": ["snapshot_date"],
        "sales_orders": ["due_date"],
    }.items():
        for c in cols:
            t[name][c] = pd.to_datetime(t[name][c].replace("", None)).dt.normalize()
    for name, cols in {
        "production_plan": ["planned_qty"], "production_actuals": ["built_qty"], "bom": ["qty_per_fg"],
        "purchase_order_lines": ["qty"], "receipts": ["qty"], "quality_checks": ["qty_passed", "qty_rejected"],
        "inventory_snapshots": ["qty_usable"], "sales_order_lines": ["qty", "unit_price"],
    }.items():
        for c in cols:
            t[name][c] = pd.to_numeric(t[name][c])
    return t


def history(t, as_of):
    lines = t["purchase_order_lines"].merge(t["purchase_orders"], on="po_id").merge(t["vendors"], on="vendor_id")
    rc = t["receipts"][t["receipts"].grn_date < as_of].merge(lines, on="po_line_id")
    rc["delay"] = (rc.grn_date - rc.promised_date).dt.days
    by_vendor = {v: g.delay.to_numpy() for v, g in rc.groupby("vendor_id")}
    by_lane = {v: g.delay.to_numpy() for v, g in rc.groupby("lane")}
    qc = t["quality_checks"][t["quality_checks"].checked_at < as_of]
    pass_rate = qc.qty_passed.sum() / max(1, qc.qty_passed.sum() + qc.qty_rejected.sum())
    po = t["purchase_orders"]
    done = po[po.approved_at < as_of]
    approval_days = ((done.approved_at - done.created_at).dt.days).to_numpy()
    return {"by_vendor": by_vendor, "by_lane": by_lane, "all": rc.delay.to_numpy(),
            "pass_rate": float(pass_rate), "approval_days": approval_days}


def delays_for(hist, vendor, lane):
    own = hist["by_vendor"].get(vendor, np.array([]))
    if len(own) >= MIN_SAMPLES:
        return own
    return np.concatenate([own, hist["by_lane"].get(lane, hist["all"])])


def arrival_chance(delays, late_already, late_allowed):
    if late_allowed < late_already:
        return 0.0
    still_open = delays[delays > late_already]
    if len(still_open) == 0:
        return STUCK_CHANCE
    return float((still_open <= late_allowed).mean())


def plan_for_month(t, month):
    plan = t["production_plan"]
    plan = plan[plan.build_date.dt.strftime("%Y-%m") == month]
    if (plan.plan_status == "final").any():
        plan = plan[plan.plan_status == "final"]
    return plan.copy()


def build_lines(t, month, as_of, flags):
    plan = plan_for_month(t, month)
    so = t["sales_orders"]
    cancelled = set(so[so.status == "cancelled"].so_id)
    dropped = plan[plan.so_id.isin(cancelled)]
    for _, r in dropped.iterrows():
        flags.append({"issue": "Plan line for a cancelled order was left out", "ref": r.plan_line_id})
    plan = plan[~plan.so_id.isin(cancelled)].sort_values(["build_date", "plan_line_id"])

    sol = t["sales_order_lines"]
    price = sol.groupby(["so_id", "fg_code"]).unit_price.first()
    fallback = sol.groupby("fg_code").unit_price.median()
    plan["unit_price"] = [price.get((s, f), np.nan) for s, f in zip(plan.so_id, plan.fg_code)]
    missing = plan.unit_price.isna()
    for _, r in plan[missing].iterrows():
        flags.append({"issue": "Product not on its sales order; used the typical price", "ref": r.plan_line_id})
    plan["unit_price"] = plan.unit_price.fillna(plan.fg_code.map(fallback))

    act = t["production_actuals"]
    act = act[(act.build_date.dt.strftime("%Y-%m") == month) & (act.build_date < as_of)]
    built = act.groupby(["so_id", "fg_code"]).built_qty.sum().to_dict()
    plan["built"] = 0.0
    for i, r in plan.iterrows():
        k = (r.so_id, r.fg_code)
        take = min(r.planned_qty, built.get(k, 0))
        plan.at[i, "built"] = take
        built[k] = built.get(k, 0) - take
    plan["remaining"] = plan.planned_qty - plan.built
    plan["need_date"] = plan.build_date.where(plan.build_date >= as_of, as_of)
    plan["value"] = plan.planned_qty * plan.unit_price
    return plan


def supply(t, as_of, hist, settings):
    po = t["purchase_orders"][t["purchase_orders"].created_at < as_of]
    lines = t["purchase_order_lines"].merge(po, on="po_id").merge(t["vendors"], on="vendor_id")
    rc = t["receipts"][t["receipts"].grn_date < as_of]
    qc = t["quality_checks"][t["quality_checks"].checked_at < as_of]
    received = rc.groupby("po_line_id").qty.sum()
    lines["open_qty"] = (lines.qty - lines.po_line_id.map(received).fillna(0)).clip(lower=0)
    lines["approved"] = lines.approved_at < as_of
    lines["promised"] = [settings.moved.get(p, d) for p, d in zip(lines.po_line_id, lines.promised_date)]

    waits = hist["approval_days"]
    age = (as_of - lines.created_at).dt.days
    extra = []
    for a, ok in zip(age, lines.approved):
        later = waits[waits >= a]
        extra.append(0 if ok else (float(np.median(later)) - a if len(later) else 7))
    lines["approval_wait"] = extra

    in_qc = rc[~rc.receipt_id.isin(qc.receipt_id)].merge(lines[["po_line_id", "so_id", "rm_code", "po_id"]], on="po_line_id")

    snaps = t["inventory_snapshots"]
    snap_day = snaps[snaps.snapshot_date <= as_of].snapshot_date.max()
    stock = snaps[snaps.snapshot_date == snap_day].copy()
    passed_since = qc[qc.checked_at >= snap_day].merge(rc, on="receipt_id").merge(
        lines[["po_line_id", "so_id", "rm_code"]], on="po_line_id")
    add = passed_since.groupby(["rm_code", "so_id"]).qty_passed.sum().reset_index().rename(columns={"qty_passed": "qty_usable"})
    act = t["production_actuals"]
    used = act[(act.build_date >= snap_day) & (act.build_date < as_of)].merge(t["bom"], on="fg_code")
    used["qty_usable"] = -used.built_qty * used.qty_per_fg
    stock = pd.concat([stock[["rm_code", "so_id", "qty_usable"]], add, used[["rm_code", "so_id", "qty_usable"]]])
    stock = stock.groupby(["rm_code", "so_id"]).qty_usable.sum().clip(lower=0)

    no_record = set(t["bom"].rm_code) - set(snaps.rm_code)
    passed = qc.merge(rc, on="receipt_id").merge(lines[["po_line_id", "so_id", "rm_code"]], on="po_line_id")
    passed = passed[passed.rm_code.isin(no_record)].groupby(["rm_code", "so_id"]).qty_passed.sum()
    all_used = act[act.build_date < as_of].merge(t["bom"], on="fg_code")
    all_used = all_used[all_used.rm_code.isin(no_record)]
    all_used = (all_used.built_qty * all_used.qty_per_fg).groupby([all_used.rm_code, all_used.so_id]).sum()
    estimated = passed.sub(all_used, fill_value=0).clip(lower=0)
    estimated = estimated[estimated.index.get_level_values(0).isin(no_record)]
    return lines, in_qc, stock, snap_day, estimated


def chance_po(row, need_date, hist, settings):
    if row.po_line_id in settings.arrived or row.po_id in settings.arrived:
        return 1.0
    pr = hist["pass_rate"]
    promised = row.promised + pd.Timedelta(days=row.approval_wait)
    if not settings.learn_supplier_delays:
        return pr if promised <= need_date else 0.0
    delays = delays_for(hist, row.vendor_id, row.lane)
    late_already = (row.as_of - pd.Timedelta(days=1) - promised).days
    late_allowed = (need_date - promised).days
    return arrival_chance(delays, late_already, late_allowed) * pr


def deadline(line, settings):
    if settings.deadline == "build_day":
        return line.need_date
    return line.build_date + pd.offsets.MonthEnd(0)


def score(t, month, as_of, settings=None):
    settings = settings or Settings()
    as_of = pd.Timestamp(as_of)
    flags = []
    hist = history(t, as_of)
    lines = build_lines(t, month, as_of, flags)
    po_lines, in_qc, stock, snap_day, estimated = supply(t, as_of, hist, settings)
    po_lines["as_of"] = as_of
    bom = t["bom"]
    pending_bom = set(bom[bom.bom_status == "pending"].fg_code)

    reserved = {k: v for k, v in stock.items() if k[1] != ""}
    free = {k[0]: v for k, v in stock.items() if k[1] == ""}
    qc_left = {(r.so_id, r.rm_code, r.receipt_id): r.qty for r in in_qc.itertuples()}
    po_left = {r.po_line_id: r.open_qty for r in po_lines.itertuples() if r.open_qty > 0}
    po_by_need = {k: g.sort_values("promised") for k, g in po_lines[po_lines.open_qty > 0].groupby(["so_id", "rm_code"])}
    rm_seen = set(t["inventory_snapshots"].rm_code)
    estimated = estimated.to_dict()
    ordered = set(t["purchase_order_lines"].rm_code)
    restocked = {rm for rm in free if rm not in ordered} if settings.restocked_parts else set()

    parts_rows = []
    results = []
    line_chunks = {}
    for line in lines.itertuples():
        need_units = line.remaining
        part_chunks = {}
        for b in bom[bom.fg_code == line.fg_code].itertuples():
            need = need_units * b.qty_per_fg
            chunks = []

            def take(available, chance, source, kind, ref):
                nonlocal need
                q = min(need, available)
                if q > 0:
                    chunks.append((q / b.qty_per_fg, chance, source, kind, ref))
                    need -= q
                return q

            k = (b.rm_code, line.so_id)
            reserved[k] = reserved.get(k, 0) - take(reserved.get(k, 0), 1.0, "stock", "In stores", "")
            if b.rm_code in restocked:
                take(need, 1.0, "stock", "Common part, restocked without a PO", "")
            free[b.rm_code] = free.get(b.rm_code, 0) - take(free.get(b.rm_code, 0), 1.0, "stock", "In stores (free stock)", "")
            estimated[k] = estimated.get(k, 0) - take(estimated.get(k, 0), 1.0, "stock", "In stores (estimated, no stock record)", "")
            for key in [q for q in qc_left if q[0] == line.so_id and q[1] == b.rm_code]:
                if need <= 0:
                    break
                ch = 1.0 if key[2] in settings.arrived else hist["pass_rate"]
                qc_left[key] -= take(qc_left[key], ch, key[2], "In quality check", key[2])
            for r in po_by_need.get((line.so_id, b.rm_code), pd.DataFrame()).itertuples():
                if need <= 0:
                    break
                if po_left.get(r.po_line_id, 0) <= 0:
                    continue
                kind = "PO with supplier" if r.approved else "PO waiting for approval"
                ch = chance_po(r, deadline(line, settings) - pd.Timedelta(days=1), hist, settings)
                po_left[r.po_line_id] -= take(po_left[r.po_line_id], ch, r.po_id, kind, r.po_line_id)
            if need > 1e-9:
                src = f"raise:{line.so_id}:{b.rm_code}"
                chunks.append((need / b.qty_per_fg, 1.0 if src in settings.arrived else 0.0, src, "No PO raised", ""))
            part_chunks[b.rm_code] = chunks
            for units, ch, source, kind, ref in chunks:
                parts_rows.append({"plan_line_id": line.plan_line_id, "rm_code": b.rm_code, "units": units,
                                   "chance": ch, "source": source, "stage": kind, "ref": ref,
                                   "no_stock_record": b.rm_code not in rm_seen})

        bom_factor = PENDING_BOM_CHANCE if line.fg_code in pending_bom and line.fg_code not in settings.arrived else 1.0
        line_chunks[line.plan_line_id] = (part_chunks, need_units, bom_factor, line.fg_code)
        expected, weakest = expected_units(part_chunks, need_units, settings.combine)
        expected *= bom_factor
        results.append({"plan_line_id": line.plan_line_id, "expected_units": line.built + expected,
                        "weakest_part": weakest})

    res = lines.merge(pd.DataFrame(results), on="plan_line_id")
    res["ready_value"] = res.expected_units * res.unit_price
    res["readiness"] = res.expected_units / res.planned_qty
    res["pending_bom"] = res.fg_code.isin(pending_bom)
    parts = pd.DataFrame(parts_rows)
    return {"lines": res, "parts": parts, "flags": flags, "snapshot_day": snap_day,
            "as_of": as_of, "month": month, "hist": hist, "chunks": line_chunks, "settings": settings,
            "po_lines": po_lines}


def expected_units(part_chunks, need_units, combine):
    if need_units <= 0:
        return 0.0, None
    edges = {0.0, float(need_units)}
    for chunks in part_chunks.values():
        acc = 0.0
        for units, *_ in chunks:
            acc += units
            edges.add(min(acc, need_units))
    edges = sorted(edges)
    total = 0.0
    worst = {}
    for lo, hi in zip(edges, edges[1:]):
        mid = (lo + hi) / 2
        per_source = {}
        for rm, chunks in part_chunks.items():
            acc = 0.0
            for units, ch, source, *_ in chunks:
                if acc <= mid < acc + units:
                    per_source[source] = min(per_source.get(source, 1.0), ch)
                    worst[rm] = min(worst.get(rm, 1.0), ch)
                    break
                acc += units
        chances = [c for s, c in per_source.items() if s != "stock"]
        if combine == "independent":
            p = float(np.prod(chances)) if chances else 1.0
        else:
            p = min(chances) if chances else 1.0
        total += (hi - lo) * p
    weakest = min(worst, key=worst.get) if worst else None
    return total, weakest


def summary(result):
    res = result["lines"]
    planned = res.value.sum()
    ready = res.ready_value.sum()
    return {"month": result["month"], "as_of": str(result["as_of"].date()),
            "score": round(float(100 * ready / planned), 1) if planned else None,
            "planned_value": int(round(planned)), "ready_value": int(round(ready)),
            "value_at_risk": int(round(planned - ready)),
            "planned_units": int(res.planned_qty.sum()), "expected_units": int(round(res.expected_units.sum()))}


def breakdown(result, by):
    res = result["lines"]
    g = res.groupby(by).agg(planned_value=("value", "sum"), ready_value=("ready_value", "sum"),
                            planned_units=("planned_qty", "sum"), expected_units=("expected_units", "sum"),
                            built_units=("built", "sum")).reset_index()
    g["score"] = (100 * g.ready_value / g.planned_value).round(1)
    g["value_at_risk"] = g.planned_value - g.ready_value
    return g


def with_raised(chunks, source):
    return {rm: [(u, 1.0 if s == source else c, s, *rest) for u, c, s, *rest in ch] for rm, ch in chunks.items()}


def chase_list(t, result):
    parts = result["parts"]
    if parts.empty:
        return pd.DataFrame()
    lines = result["lines"].set_index("plan_line_id")
    combine = result["settings"].combine
    po = t["purchase_orders"].set_index("po_id")
    vendors = t["vendors"].set_index("vendor_id")
    people = t["people"].set_index("person_id")
    pol = t["purchase_order_lines"].merge(t["purchase_orders"], on="po_id")
    usual_buyer = pol.groupby("rm_code").buyer_id.agg(lambda s: s.mode().iloc[0]).to_dict()
    names = t["products"].set_index("product_code").name.to_dict()
    open_po = result["po_lines"].set_index("po_line_id")

    risky = parts[parts.chance < 0.999]
    actions = []
    for source, g in risky.groupby("source"):
        gain = 0.0
        for pl in g.plan_line_id.unique():
            chunks, need, factor, _ = result["chunks"][pl]
            before, _ = expected_units(chunks, need, combine)
            after, _ = expected_units(with_raised(chunks, source), need, combine)
            gain += (after - before) * factor * lines.at[pl, "unit_price"]
        stage = g.stage.iloc[0]
        rm = g.rm_code.iloc[0]
        units = g.units.sum()
        if stage == "No PO raised":
            so_id = source.split(":")[1]
            owner = usual_buyer.get(rm, PURCHASE_HEAD)
            action = f"Raise a PO for {units:,.0f} x {names.get(rm, rm)} ({rm}) for {so_id}"
            vendor = ""
        elif stage == "In quality check":
            owner = QUALITY_HEAD
            action = f"Finish the quality check on delivery {source} ({names.get(rm, rm)})"
            vendor = ""
        else:
            p = po.loc[source]
            vendor = vendors.at[p.vendor_id, "name"]
            ref = open_po.loc[g.ref.iloc[0]]
            if stage == "PO waiting for approval":
                owner = PURCHASE_HEAD
                action = f"Approve {source} ({vendor}, {names.get(rm, rm)})"
            else:
                owner = p.buyer_id
                late = (result["as_of"] - ref.promised).days
                when = f"{late} day{'s' if late != 1 else ''} late" if late > 0 else f"due {ref.promised.date()}"
                action = f"Chase {vendor} on {source} ({names.get(rm, rm)}, {when})"
        actions.append({"action": action, "stage": stage, "owner_id": owner, "owner": people.at[owner, "name"],
                        "role": people.at[owner, "role"], "value_unlocked": gain, "source": source,
                        "vendor": vendor, "parts": ", ".join(sorted(g.rm_code.unique())),
                        "orders": ", ".join(sorted(lines.loc[g.plan_line_id.unique(), "so_id"].unique())),
                        "units_short": units})

    for fg in result["lines"][result["lines"].pending_bom].fg_code.unique():
        sub = result["lines"][result["lines"].fg_code == fg]
        gain = (sub.ready_value / PENDING_BOM_CHANCE - sub.ready_value).sum()
        actions.append({"action": f"Approve the parts list (BOM) for {names.get(fg, fg)} ({fg})", "stage": "BOM not approved",
                        "owner_id": NPD_HEAD, "owner": people.at[NPD_HEAD, "name"], "role": people.at[NPD_HEAD, "role"],
                        "value_unlocked": gain, "source": fg, "vendor": "", "parts": "",
                        "orders": ", ".join(sorted(sub.so_id.unique())), "units_short": 0})

    total = result["lines"].value.sum()
    out = pd.DataFrame(actions).sort_values("value_unlocked", ascending=False).reset_index(drop=True)
    out["score_gain"] = (100 * out.value_unlocked / total).round(2)
    out.insert(0, "rank", out.index + 1)
    return out


if __name__ == "__main__":
    with sqlite3.connect(DB_PATH) as conn:
        t = load(conn)
    for month, as_of in [("2026-11", "2026-11-01"), ("2026-12", "2026-12-15"), ("2027-01", "2026-12-15")]:
        print(summary(score(t, month, as_of)))
    result = score(t, "2026-12", "2026-12-15")
    print(chase_list(t, result)[["rank", "action", "owner", "score_gain"]].head(10).to_string(index=False))