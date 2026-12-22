"""
이탈/LTV 모델 수정 전후 비교. 로컬 parquet를 읽기만 하고 결과는 화면에 출력한다.

    python analysis/compare_model_fix.py [churn|ltv]

모델 종류와 하이퍼파라미터(XGBoost)는 고정하고 데이터 구성만 한 단계씩 바꾼다.
"""
import glob
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "data_generator"))
import features as F

PARAMS = dict(n_estimators=300, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42)


def load(table, columns):
    files = sorted(glob.glob(str(ROOT / "data/analytics" / table / "date=*/data.parquet")))
    with ThreadPoolExecutor(4) as pool:
        return pd.concat(pool.map(lambda f: pd.read_parquet(f, columns=columns), files), ignore_index=True)


def capture(y, score, share):
    """점수 상위 share 유저가 전체 y의 몇 %를 차지하는지."""
    order = np.argsort(-np.asarray(score), kind="stable")[: int(len(y) * share)]
    return np.asarray(y)[order].sum() / np.asarray(y).sum()


def churn_row(name, tr, te, cols, target="is_churned"):
    pos = (tr[target] == 0).sum() / (tr[target] == 1).sum()
    model = XGBClassifier(max_depth=6, scale_pos_weight=pos, **PARAMS).fit(tr[cols], tr[target])
    s = model.predict_proba(te[cols])[:, 1]
    y = te[target]
    print(f"{name:<34} AUC={roc_auc_score(y, s):.4f}  PR-AUC={average_precision_score(y, s):.3f}  "
          f"F1={f1_score(y, s > 0.5):.3f}  이탈률={y.mean():.3f}  상위20%포착={capture(y, s, 0.2):.3f}  n={len(y):,}")
    return model, s


def ltv_row(name, y, pred):
    rmse = mean_squared_error(y, pred) ** 0.5
    print(f"{name:<34} RMSE={rmse:>8,.0f}  평균예측 대비={rmse / np.std(y):.3f}  R2={r2_score(y, pred):.3f}  "
          f"상위5%매출비중={capture(y, pred, 0.05):.3f}  타깃평균={np.mean(y):,.0f}  n={len(y):,}")


def old_style(events, purchases):
    """수정 전 방식 재현: 전체 기간 집계, 조인으로 부풀려진 값과 정상 값을 함께 만든다."""
    g = events.groupby("user_id")
    df = pd.DataFrame({
        "max_level": g["level"].max(), "total_playtime": g["playtime_minutes"].sum(),
        "total_gacha": g["gacha_try_count"].sum(), "active_days_ok": g.size(),
        "avg_daily_playtime": g["playtime_minutes"].mean(), "avg_sessions": g["session_count"].mean(),
        "max_consec_login": g["consecutive_login_days"].max(), "last": g["event_date"].max(),
    })
    p = purchases.groupby("user_id")
    df["total_spent"] = p["purchase_amount"].sum()
    df["purchase_count_ok"] = p.size()
    df["avg_purchase_amount"] = p["purchase_amount"].mean()
    df["old_target"] = p["cumulative_amount"].max()        # 하루 안에서만 누적된 값의 최댓값
    df["true_target"] = p["purchase_amount"].sum()
    df["active_days_dup"] = df["active_days_ok"] ** 2      # 스냅샷 n행 × 이벤트 n행
    df["purchase_count_dup"] = df["purchase_count_ok"] * df["active_days_ok"]
    df["is_churned"] = (df["last"] < events["event_date"].max() - pd.Timedelta(days=13)).astype(int)
    return df


def run_churn(events, purchases, old):
    old = old.fillna({"total_spent": 0})
    base = ["max_level", "total_playtime", "total_gacha", "total_spent",
            "avg_daily_playtime", "avg_sessions", "max_consec_login"]
    tr, te = train_test_split(old, test_size=0.2, random_state=42, stratify=old["is_churned"])
    churn_row("0. 수정 전", tr, te, base + ["active_days_dup"])
    churn_row("1. 조인 버그만 수정", tr, te, base + ["active_days_ok"])

    ev, pu = F.prepare(events, purchases)
    d = F.build_dataset(ev, pu, "churn")
    model, s = churn_row("2. 기준일 분리 + 시간 분할 (최종)", d[~d.is_test], d[d.is_test], F.CHURN_FEATURES)
    te = d[d.is_test].assign(s=s)
    print("   규칙만 사용(마지막 접속 후 경과일) AUC =", round(roc_auc_score(te.is_churned, te.days_since_last_login), 4))
    print("   규칙만 사용(첫 접속 후 경과일, 짧을수록 위험) AUC =",
          round(roc_auc_score(te.is_churned, -te.days_since_first_login), 4),
          " 상위20%포착 =", round(capture(te.is_churned, -te.days_since_first_login, 0.2), 4))
    print("   기준일별 AUC:", {str(c.date()): (round(roc_auc_score(g.is_churned, g.s), 3), int(g.is_churned.sum()))
                          for c, g in te.groupby("cutoff")}, "(AUC, 이탈자 수)")
    imp = pd.Series(model.feature_importances_, F.CHURN_FEATURES).sort_values(ascending=False)
    print("   중요도:", imp.round(3).to_dict())

    # 생성 방식이 한 번도 바뀌지 않은 구간(2026-04-17까지)만으로 재확인
    clean = F.build_dataset(ev[ev.event_date < "2026-04-18"], pu[pu.purchase_date < "2026-04-18"], "churn")
    churn_row("참고. 2026-04-17까지만 사용", clean[~clean.is_test], clean[clean.is_test], F.CHURN_FEATURES)
    mixed = F.build_dataset(ev, pu, "churn", breaks=[])
    churn_row("참고. 데이터 경계를 안 거르면", mixed[~mixed.is_test], mixed[mixed.is_test], F.CHURN_FEATURES)


def run_ltv(events, purchases, old):
    def fit(tr, te, cols, target):
        return XGBRegressor(max_depth=5, **PARAMS).fit(tr[cols], tr[target]).predict(te[cols])

    base = ["max_level", "total_playtime", "total_gacha", "avg_purchase_amount"]
    payers = old[old["old_target"] > 0]
    tr, te = train_test_split(payers, test_size=0.2, random_state=42)
    ltv_row("0. 수정 전", te.old_target, fit(tr, te, base + ["purchase_count_dup"], "old_target"))
    ltv_row("1. 조인 버그만 수정", te.old_target, fit(tr, te, base + ["purchase_count_ok"], "old_target"))
    ltv_row("2. +타깃을 실제 누적액으로", te.true_target, fit(tr, te, base + ["purchase_count_ok"], "true_target"))

    ev, pu = F.prepare(events, purchases)
    d = F.build_dataset(ev, pu, "ltv")
    tr, te = d[~d.is_test], d[d.is_test]
    y = te.ltv_30d
    ltv_row("3. +기준일 분리, 시간 분할 (최종)", y, fit(tr, te, F.LTV_FEATURES, "ltv_30d"))
    ltv_row("   비교: 전원 평균값", y, np.full(len(y), tr.ltv_30d.mean()))
    means = tr.groupby(tr.past_total_spent > 0).ltv_30d.mean()
    ltv_row("   비교: 결제 이력 유무별 평균", y, (te.past_total_spent > 0).map(means))
    had = te.past_total_spent > 0
    print(f"   결제 이력 있음: 유저의 {had.mean():.1%}, 이후 30일 매출의 {y[had].sum() / y.sum():.1%}")


if __name__ == "__main__":
    which = sys.argv[1:] or ["churn", "ltv"]
    events = load("events", ["user_id", "event_date", "playtime_minutes", "level", "gacha_try_count",
                             "session_count", "consecutive_login_days"])
    purchases = load("purchases", ["user_id", "purchase_date", "purchase_amount", "cumulative_amount"])
    events["event_date"] = pd.to_datetime(events["event_date"])
    old = old_style(events, purchases)
    for name in which:
        print(f"\n[{name}]")
        {"churn": run_churn, "ltv": run_ltv}[name](events, purchases, old)
