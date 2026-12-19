import sqlite3

import numpy as np
import pytest

from engine import (STUCK_CHANCE, Settings, arrival_chance, breakdown, chase_list, delays_for, expected_units,
                    load, score, summary, with_raised)
from load_data import DB_PATH


def chunks(*items):
    return [(units, chance, source, "stage", "") for units, chance, source in items]


def test_part_in_stock_is_certain():
    parts = {"glass": chunks((100, 1.0, "stock")), "motor": chunks((100, 1.0, "stock"))}
    assert expected_units(parts, 100, "weakest")[0] == 100


def test_one_missing_part_blocks_the_build():
    parts = {"glass": chunks((100, 1.0, "stock")), "motor": chunks((100, 0.0, "raise:SO-1:motor"))}
    assert expected_units(parts, 100, "weakest")[0] == 0


def test_partial_supply_builds_only_what_is_covered():
    parts = {"glass": chunks((100, 1.0, "stock")), "motor": chunks((60, 1.0, "stock"), (40, 0.0, "raise:SO-1:motor"))}
    assert expected_units(parts, 100, "weakest")[0] == pytest.approx(60)


def test_weakest_part_sets_the_chance():
    parts = {"glass": chunks((100, 0.9, "PO-1")), "motor": chunks((100, 0.5, "PO-2"))}
    assert expected_units(parts, 100, "weakest")[0] == pytest.approx(50)
    assert expected_units(parts, 100, "independent")[0] == pytest.approx(45)


def test_parts_on_the_same_po_count_once():
    parts = {"glass": chunks((100, 0.5, "PO-1")), "motor": chunks((100, 0.5, "PO-1"))}
    assert expected_units(parts, 100, "independent")[0] == pytest.approx(50)


def test_weakest_part_is_reported():
    parts = {"glass": chunks((100, 0.9, "PO-1")), "motor": chunks((100, 0.2, "PO-2"))}
    assert expected_units(parts, 100, "weakest")[1] == "motor"


def test_nothing_left_to_build():
    assert expected_units({}, 0, "weakest") == (0.0, None)


def test_raising_a_source_makes_it_certain():
    parts = {"motor": chunks((100, 0.0, "raise:SO-1:motor"))}
    raised = with_raised(parts, "raise:SO-1:motor")
    assert expected_units(raised, 100, "weakest")[0] == 100


def test_arrival_chance_uses_only_deliveries_still_open():
    delays = np.array([0, 5, 10, 20, 30])
    assert arrival_chance(delays, late_already=-1, late_allowed=10) == pytest.approx(3 / 5)
    assert arrival_chance(delays, late_already=7, late_allowed=20) == pytest.approx(2 / 3)


def test_arrival_chance_is_zero_when_deadline_already_passed():
    assert arrival_chance(np.array([1, 2, 3]), late_already=10, late_allowed=5) == 0.0


def test_po_older_than_any_past_delivery_counts_as_stuck():
    assert arrival_chance(np.array([1, 2, 3]), late_already=50, late_allowed=80) == STUCK_CHANCE


def test_supplier_with_few_deliveries_borrows_from_its_lane():
    hist = {"by_vendor": {"V1": np.array([1, 2])}, "by_lane": {"Import": np.array([10] * 20)}, "all": np.array([5])}
    assert len(delays_for(hist, "V1", "Import")) == 22
    hist["by_vendor"]["V1"] = np.arange(30)
    assert len(delays_for(hist, "V1", "Import")) == 30


@pytest.fixture(scope="module")
def december():
    if not DB_PATH.exists():
        pytest.skip("run load_data.py first")
    with sqlite3.connect(DB_PATH) as conn:
        t = load(conn)
    return t, score(t, "2026-12", "2026-12-15")


def test_totals_agree_across_views(december):
    _, result = december
    month = summary(result)
    for by in ["build_date", "so_id", "fg_code"]:
        b = breakdown(result, by)
        assert b.planned_value.sum() == pytest.approx(month["planned_value"], abs=1)
        assert b.ready_value.sum() == pytest.approx(month["ready_value"], abs=1)


def test_score_is_a_percentage(december):
    _, result = december
    lines = result["lines"]
    assert 0 <= summary(result)["score"] <= 100
    assert (lines.expected_units <= lines.planned_qty + 1e-6).all()
    assert (lines.expected_units >= lines.built - 1e-6).all()


def test_cancelled_orders_are_left_out(december):
    t, result = december
    cancelled = set(t["sales_orders"].query("status == 'cancelled'").so_id)
    assert not result["lines"].so_id.isin(cancelled).any()
    assert any("cancelled" in f["issue"] for f in result["flags"])


def test_future_data_is_not_used():
    if not DB_PATH.exists():
        pytest.skip("run load_data.py first")
    with sqlite3.connect(DB_PATH) as conn:
        t = load(conn)
    before = summary(score(t, "2026-11", "2026-11-01"))["score"]
    t["receipts"] = t["receipts"][t["receipts"].grn_date < "2026-11-01"]
    t["quality_checks"] = t["quality_checks"][t["quality_checks"].checked_at < "2026-11-01"]
    t["purchase_orders"] = t["purchase_orders"][t["purchase_orders"].created_at < "2026-11-01"]
    assert summary(score(t, "2026-11", "2026-11-01"))["score"] == before


def test_chase_list_is_ranked_and_owned(december):
    t, result = december
    chase = chase_list(t, result)
    assert chase.value_unlocked.is_monotonic_decreasing
    assert chase.owner.notna().all()


def test_learning_supplier_delays_lowers_overconfidence(december):
    t, _ = december
    learned = summary(score(t, "2026-11", "2026-11-01"))["score"]
    naive = summary(score(t, "2026-11", "2026-11-01", Settings(learn_supplier_delays=False)))["score"]
    assert learned < naive