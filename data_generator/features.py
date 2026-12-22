"""
이탈 / LTV 모델용 피처와 라벨 생성 (DAG 3, analysis/compare_model_fix.py 공용)

원칙
  1. 기준일(cutoff)까지의 기록으로만 피처를 만들고, 라벨은 기준일 다음 날부터의 기록으로만 만든다.
  2. events / purchases를 각각 유저당 1행으로 집계한 뒤에 합친다. (로그끼리 직접 조인하면 행이 곱해짐)
  3. 이미 떠난 유저는 맞힐 대상이 아니므로, 기준일 직전 14일 안에 접속한 유저만 사용한다.
"""
from __future__ import annotations

import pandas as pd

CHURN_HORIZON = 14   # 기준일 이후 14일간 접속이 없으면 이탈
LTV_HORIZON   = 30   # 기준일 이후 30일간의 실제 결제액 합계
ACTIVE_WINDOW = 14   # 기준일 직전 14일 안에 접속한 유저만 예측 대상
LOOKBACK      = 28   # 행동 피처 집계 기간
TEST_FRACTION = 0.25 # 가장 최근 기준일 25%를 테스트로 사용

# 합성 데이터의 생성 방식이 바뀐 날 (backfill <-> incremental 전환).
# 이 날을 걸치면 유저가 한꺼번에 사라지거나 나타나 가짜 이탈이 생기므로 해당 기준일은 제외한다.
DATA_BREAKS = ["2026-04-18", "2026-05-28", "2026-10-20"]

CHURN_FEATURES = [
    "days_since_last_login", "active_days_7d", "active_days_14d", "active_days_28d",
    "days_since_first_login", "playtime_28d", "avg_daily_playtime", "avg_sessions",
    "gacha_28d", "past_total_spent",
]

LTV_FEATURES = [
    "past_total_spent", "past_purchase_count", "past_avg_purchase",
    "past_spent_28d", "days_since_last_purchase",
    "days_since_last_login", "active_days_28d", "days_since_first_login",
    "playtime_28d", "gacha_28d",
]

EVENT_COLUMNS    = ["user_id", "event_date", "playtime_minutes", "session_count", "gacha_try_count"]
PURCHASE_COLUMNS = ["user_id", "purchase_date", "purchase_amount"]


def prepare(events: pd.DataFrame, purchases: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """날짜 타입 통일."""
    events    = events[EVENT_COLUMNS].assign(event_date=pd.to_datetime(events["event_date"]))
    purchases = purchases[PURCHASE_COLUMNS].assign(
        purchase_date=pd.to_datetime(purchases["purchase_date"])
    )
    return events, purchases


def build_features(events: pd.DataFrame, purchases: pd.DataFrame, cutoff) -> pd.DataFrame:
    """cutoff 당일까지의 기록만 사용해 유저당 1행의 피처를 만든다."""
    cutoff = pd.Timestamp(cutoff)
    ev = events[events["event_date"] <= cutoff]
    pu = purchases[purchases["purchase_date"] <= cutoff]

    # ── events → 유저당 1행 ──
    login = ev.groupby("user_id")["event_date"].agg(["min", "max"])
    feat = pd.DataFrame({
        "days_since_last_login":  (cutoff - login["max"]).dt.days,
        "days_since_first_login": (cutoff - login["min"]).dt.days,
    })
    feat = feat[feat["days_since_last_login"] < ACTIVE_WINDOW]

    for days in (7, 14, 28):
        recent = ev[ev["event_date"] > cutoff - pd.Timedelta(days=days)]
        feat[f"active_days_{days}d"] = recent.groupby("user_id")["event_date"].nunique()

    behavior = ev[ev["event_date"] > cutoff - pd.Timedelta(days=LOOKBACK)].groupby("user_id").agg(
        playtime_28d=("playtime_minutes", "sum"),
        avg_daily_playtime=("playtime_minutes", "mean"),
        avg_sessions=("session_count", "mean"),
        gacha_28d=("gacha_try_count", "sum"),
    )
    feat = feat.join(behavior)

    # ── purchases → 유저당 1행 ──
    spend = pu.groupby("user_id").agg(
        past_total_spent=("purchase_amount", "sum"),
        past_purchase_count=("purchase_amount", "size"),
        past_avg_purchase=("purchase_amount", "mean"),
        last_purchase=("purchase_date", "max"),
    )
    spend["days_since_last_purchase"] = (cutoff - spend.pop("last_purchase")).dt.days
    recent_pu = pu[pu["purchase_date"] > cutoff - pd.Timedelta(days=LOOKBACK)]
    spend["past_spent_28d"] = recent_pu.groupby("user_id")["purchase_amount"].sum()

    # 양쪽 모두 유저당 1행이므로 조인해도 행이 늘지 않는다
    feat = feat.join(spend)
    feat["days_since_last_purchase"] = feat["days_since_last_purchase"].fillna(9999)  # 결제 이력 없음
    return feat.fillna(0).astype(float).reset_index()


def add_churn_label(feat: pd.DataFrame, events: pd.DataFrame, cutoff) -> pd.DataFrame:
    """기준일 다음 날부터 14일간 한 번도 접속하지 않으면 1."""
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=CHURN_HORIZON)
    future = events[(events["event_date"] > cutoff) & (events["event_date"] <= end)]
    return feat.assign(is_churned=(~feat["user_id"].isin(future["user_id"])).astype(int))


def add_ltv_label(feat: pd.DataFrame, purchases: pd.DataFrame, cutoff) -> pd.DataFrame:
    """기준일 다음 날부터 30일간의 실제 결제액 합계. 결제가 없으면 0."""
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=LTV_HORIZON)
    future = purchases[(purchases["purchase_date"] > cutoff) & (purchases["purchase_date"] <= end)]
    paid = future.groupby("user_id")["purchase_amount"].sum()
    return feat.assign(ltv_30d=feat["user_id"].map(paid).fillna(0.0))


def valid_cutoffs(first_date, last_date, horizon: int, breaks=DATA_BREAKS) -> list[pd.Timestamp]:
    """라벨 기간이 끝까지 관측된 기준일 목록. horizon 간격이라 라벨 기간끼리 겹치지 않는다."""
    first, last = pd.Timestamp(first_date), pd.Timestamp(last_date)
    cutoffs = []
    cutoff = last - pd.Timedelta(days=horizon)
    while cutoff - pd.Timedelta(days=LOOKBACK - 1) >= first:
        start = cutoff - pd.Timedelta(days=LOOKBACK - 1)
        end   = cutoff + pd.Timedelta(days=horizon)
        if not any(start < pd.Timestamp(b) <= end for b in breaks):
            cutoffs.append(cutoff)
        cutoff -= pd.Timedelta(days=horizon)
    return sorted(cutoffs)


def build_dataset(events, purchases, target: str, breaks=DATA_BREAKS) -> pd.DataFrame:
    """여러 기준일의 피처+라벨을 쌓고, 최근 기준일을 테스트로 표시한다. target: 'churn' | 'ltv'"""
    horizon = CHURN_HORIZON if target == "churn" else LTV_HORIZON
    cutoffs = valid_cutoffs(events["event_date"].min(), events["event_date"].max(), horizon, breaks)
    if len(cutoffs) < 2:
        raise ValueError(f"{target}: 학습/테스트로 나눌 기준일이 부족합니다 ({len(cutoffs)}개)")

    n_test = max(1, round(len(cutoffs) * TEST_FRACTION))
    parts = []
    for i, cutoff in enumerate(cutoffs):
        feat = build_features(events, purchases, cutoff)
        feat = (add_churn_label(feat, events, cutoff) if target == "churn"
                else add_ltv_label(feat, purchases, cutoff))
        parts.append(feat.assign(cutoff=cutoff, is_test=i >= len(cutoffs) - n_test))
    return pd.concat(parts, ignore_index=True)
