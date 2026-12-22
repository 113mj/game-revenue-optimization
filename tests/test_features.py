"""피처/라벨 생성 검증: python -m pytest tests"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "data_generator"))
import features as F

CUTOFF = pd.Timestamp("2025-09-01")


def _data():
    ev = pd.DataFrame(
        [("A", "2025-08-20"), ("A", "2025-08-30"), ("A", "2025-09-01"), ("A", "2025-09-15"),
         ("B", "2025-08-31"), ("B", "2025-09-16"),      # 15일 뒤 접속 → 이탈
         ("C", "2025-08-01")],                          # 이미 떠난 유저 → 대상 아님
        columns=["user_id", "event_date"],
    ).assign(playtime_minutes=10, session_count=1, gacha_try_count=2)
    pu = pd.DataFrame(
        [("A", "2025-08-20", 1000.0), ("A", "2025-08-20", 500.0), ("A", "2025-09-01", 300.0),
         ("A", "2025-09-02", 70.0), ("A", "2025-10-01", 7.0), ("A", "2025-10-02", 9999.0)],
        columns=["user_id", "purchase_date", "purchase_amount"],
    )
    return F.prepare(ev, pu)


def test_no_join_fanout():
    f = F.build_features(*_data(), CUTOFF).set_index("user_id")
    assert list(f.index) == ["A", "B"]
    assert f.loc["A", "active_days_28d"] == 3
    assert f.loc["A", "playtime_28d"] == 30
    assert f.loc["A", "past_purchase_count"] == 3
    assert f.loc["A", "past_total_spent"] == 1800


def test_labels_use_only_future_window():
    ev, pu = _data()
    f = F.build_features(ev, pu, CUTOFF)
    assert F.add_churn_label(f, ev, CUTOFF).set_index("user_id")["is_churned"].to_dict() == {"A": 0, "B": 1}
    assert F.add_ltv_label(f, pu, CUTOFF).set_index("user_id")["ltv_30d"].to_dict() == {"A": 77.0, "B": 0.0}


def test_future_records_do_not_change_features():
    ev, pu = _data()
    full = F.build_features(ev, pu, CUTOFF)
    past = F.build_features(ev[ev.event_date <= CUTOFF], pu[pu.purchase_date <= CUTOFF], CUTOFF)
    pd.testing.assert_frame_equal(full, past)


def test_cutoffs_avoid_breaks_and_unobserved_labels():
    cs = F.valid_cutoffs("2025-07-01", "2025-12-31", 14, breaks=["2025-10-15"])
    assert max(cs) == pd.Timestamp("2025-12-17")
    for c in cs:
        assert not (c - pd.Timedelta(days=27) < pd.Timestamp("2025-10-15") <= c + pd.Timedelta(days=14))
