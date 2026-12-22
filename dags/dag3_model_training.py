"""
DAG 3 - 매주 월요일 새벽 4시 자동 실행 (DAG 2 완료 후)

Task 흐름:
  1. load_features         : BigQuery 로그 → 기준일별 피처/라벨 생성 (data_generator/features.py)
  2. train_churn_model     : XGBoost + LightGBM 이탈 예측 → MLflow 비교 로깅
  3. train_ltv_model       : XGBoost + LightGBM LTV 예측 → MLflow 비교 로깅
  4. update_churn_scores   : 최고 성능 모델로 이탈 스코어 갱신 → BigQuery 업데이트
"""
from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

sys.path.insert(0, "/opt/airflow/data_generator")

log = logging.getLogger(__name__)

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")

DEFAULT_ARGS = {
    "owner": "game-revenue",
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
    "email_on_failure": False,
}

# ── Task 1: BigQuery에서 피처 로드 ─────────────────────────────────────────────
def load_features(**context) -> None:
    from google.cloud import bigquery
    from config import GCP_PROJECT_ID, BQ_DATASET, OUTPUT_DIR
    import features as F

    log.info("DAG3 - BigQuery에서 로그 로드 중...")
    bq = bigquery.Client(project=GCP_PROJECT_ID)
    dataset = f"{GCP_PROJECT_ID}.{BQ_DATASET}"

    # 두 로그를 SQL에서 직접 조인하지 않고 따로 읽는다. 유저당 1행 집계는 features.py에서 한다.
    events = bq.query(f"SELECT {', '.join(F.EVENT_COLUMNS)} FROM `{dataset}.events`").to_dataframe()
    purchases = bq.query(f"SELECT {', '.join(F.PURCHASE_COLUMNS)} FROM `{dataset}.purchases`").to_dataframe()
    events, purchases = F.prepare(events, purchases)

    feat_dir = OUTPUT_DIR / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    churn_df = F.build_dataset(events, purchases, "churn")
    ltv_df   = F.build_dataset(events, purchases, "ltv")
    churn_df.to_parquet(feat_dir / "churn_features.parquet", index=False)
    ltv_df.to_parquet(feat_dir   / "ltv_features.parquet",   index=False)

    # 스코어링용: 데이터의 마지막 날을 기준일로 한 현재 활성 유저
    as_of = events["event_date"].max()
    scoring_df = F.build_features(events, purchases, as_of)
    scoring_df.to_parquet(feat_dir / "churn_scoring.parquet", index=False)

    log.info(
        f"DAG3 - 피처 생성 완료: churn={len(churn_df):,}행, ltv={len(ltv_df):,}행, "
        f"scoring={len(scoring_df):,}명 (기준일 {as_of.date()})"
    )


# ── Task 2: 이탈 예측 모델 학습 (XGBoost vs LightGBM) ─────────────────────────
def train_churn_model(**context) -> None:
    import mlflow
    import numpy as np
    import pandas as pd
    import lightgbm as lgb
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    from xgboost import XGBClassifier
    from config import OUTPUT_DIR
    from features import CHURN_FEATURES

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("churn_prediction")

    df = pd.read_parquet(OUTPUT_DIR / "features" / "churn_features.parquet")
    # 무작위 분할이 아니라 시간 분할: 과거 기준일로 학습하고 최근 기준일로 평가
    train, test = df[~df["is_test"]], df[df["is_test"]]
    X_train, y_train = train[CHURN_FEATURES], train["is_churned"]
    X_test,  y_test  = test[CHURN_FEATURES],  test["is_churned"]

    model_dir = OUTPUT_DIR / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    today     = datetime.now().strftime("%Y%m%d")
    results   = {}
    scale_pos = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    # ── XGBoost ───────────────────────────────────────────────────────────────
    with mlflow.start_run(run_name=f"churn_xgb_{today}"):
        params = {
            "n_estimators": 300, "max_depth": 6, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8,
            "scale_pos_weight": scale_pos, "random_state": 42, "eval_metric": "auc",
        }
        mlflow.log_params({"model": "xgboost", **params})

        xgb = XGBClassifier(**params)
        xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        y_score = xgb.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_score)
        ap  = average_precision_score(y_test, y_score)
        f1  = f1_score(y_test, xgb.predict(X_test))
        mlflow.log_metrics({"auc": auc, "pr_auc": ap, "f1": f1, "train_size": len(X_train)})
        xgb.save_model(str(model_dir / "churn_xgb.json"))
        results["xgb"] = {"auc": auc, "pr_auc": ap, "f1": f1}
        log.info(f"XGBoost churn — AUC={auc:.4f}, F1={f1:.4f}")

    # ── LightGBM ──────────────────────────────────────────────────────────────
    with mlflow.start_run(run_name=f"churn_lgbm_{today}"):
        lgbm_params = {
            "n_estimators": 300, "max_depth": 6, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8,
            "scale_pos_weight": scale_pos, "random_state": 42, "verbose": -1,
        }
        mlflow.log_params({"model": "lightgbm", **lgbm_params})

        lgbm = lgb.LGBMClassifier(**lgbm_params)
        lgbm.fit(X_train, y_train, eval_set=[(X_test, y_test)])

        y_score = lgbm.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_score)
        ap  = average_precision_score(y_test, y_score)
        f1  = f1_score(y_test, lgbm.predict(X_test))
        mlflow.log_metrics({"auc": auc, "pr_auc": ap, "f1": f1, "train_size": len(X_train)})
        lgbm.booster_.save_model(str(model_dir / "churn_lgbm.txt"))
        results["lgbm"] = {"auc": auc, "pr_auc": ap, "f1": f1}
        log.info(f"LightGBM churn — AUC={auc:.4f}, F1={f1:.4f}")

    # 최고 모델(AUC 기준) 메타 저장
    best = max(results, key=lambda k: results[k]["auc"])
    meta = {"best_churn_model": best, "features": CHURN_FEATURES, "churn_xgb": results["xgb"], "churn_lgbm": results["lgbm"]}
    with open(model_dir / "churn_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    log.info(f"Best churn model: {best} (AUC={results[best]['auc']:.4f})")


# ── Task 3: LTV 예측 모델 학습 (XGBoost vs LightGBM) ─────────────────────────
def train_ltv_model(**context) -> None:
    import mlflow
    import numpy as np
    import pandas as pd
    import lightgbm as lgb
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from xgboost import XGBRegressor
    from config import OUTPUT_DIR
    from features import LTV_FEATURES

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("ltv_prediction")

    df = pd.read_parquet(OUTPUT_DIR / "features" / "ltv_features.parquet")
    train, test = df[~df["is_test"]], df[df["is_test"]]
    X_train, y_train = train[LTV_FEATURES], train["ltv_30d"]
    X_test,  y_test  = test[LTV_FEATURES],  test["ltv_30d"]

    model_dir = OUTPUT_DIR / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    today   = datetime.now().strftime("%Y%m%d")
    results = {}

    # ── XGBoost ───────────────────────────────────────────────────────────────
    with mlflow.start_run(run_name=f"ltv_xgb_{today}"):
        params = {
            "n_estimators": 300, "max_depth": 5, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42,
        }
        mlflow.log_params({"model": "xgboost", **params})

        xgb = XGBRegressor(**params)
        xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        y_pred = xgb.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae  = float(mean_absolute_error(y_test, y_pred))
        r2   = float(r2_score(y_test, y_pred))
        mlflow.log_metrics({"rmse": rmse, "mae": mae, "r2": r2, "train_size": len(X_train)})
        xgb.save_model(str(model_dir / "ltv_xgb.json"))
        results["xgb"] = {"rmse": rmse, "mae": mae, "r2": r2}
        log.info(f"XGBoost LTV — RMSE={rmse:.2f}, MAE={mae:.2f}")

    # ── LightGBM ──────────────────────────────────────────────────────────────
    with mlflow.start_run(run_name=f"ltv_lgbm_{today}"):
        lgbm_params = {
            "n_estimators": 300, "max_depth": 5, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42, "verbose": -1,
        }
        mlflow.log_params({"model": "lightgbm", **lgbm_params})

        lgbm = lgb.LGBMRegressor(**lgbm_params)
        lgbm.fit(X_train, y_train, eval_set=[(X_test, y_test)])

        y_pred = lgbm.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae  = float(mean_absolute_error(y_test, y_pred))
        r2   = float(r2_score(y_test, y_pred))
        mlflow.log_metrics({"rmse": rmse, "mae": mae, "r2": r2, "train_size": len(X_train)})
        lgbm.booster_.save_model(str(model_dir / "ltv_lgbm.txt"))
        results["lgbm"] = {"rmse": rmse, "mae": mae, "r2": r2}
        log.info(f"LightGBM LTV — RMSE={rmse:.2f}, MAE={mae:.2f}")

    # 최고 모델(RMSE 기준) 메타 저장
    best = min(results, key=lambda k: results[k]["rmse"])
    meta = {"best_ltv_model": best, "features": LTV_FEATURES, "ltv_xgb": results["xgb"], "ltv_lgbm": results["lgbm"]}
    with open(model_dir / "ltv_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    log.info(f"Best LTV model: {best} (RMSE={results[best]['rmse']:.2f})")


# ── Task 4: 이탈 스코어 갱신 → BigQuery 업데이트 ──────────────────────────────
def update_churn_scores(**context) -> None:
    import pandas as pd
    import numpy as np
    import lightgbm as lgb
    from xgboost import XGBClassifier
    from google.cloud import bigquery
    from config import GCP_PROJECT_ID, BQ_DATASET, OUTPUT_DIR
    from features import CHURN_FEATURES

    model_dir = OUTPUT_DIR / "models"
    feat_path = OUTPUT_DIR / "features" / "churn_scoring.parquet"

    # 최고 모델 선택
    meta_path = model_dir / "churn_meta.json"
    best = "xgb"
    if meta_path.exists():
        with open(meta_path) as f:
            best = json.load(f).get("best_churn_model", "xgb")

    df = pd.read_parquet(feat_path)

    if best == "lgbm" and (model_dir / "churn_lgbm.txt").exists():
        booster = lgb.Booster(model_file=str(model_dir / "churn_lgbm.txt"))
        df["churn_risk_score"] = booster.predict(df[CHURN_FEATURES]).round(4)
        log.info("update_churn_scores: LightGBM 모델 사용")
    else:
        model_path = model_dir / "churn_xgb.json"
        if not model_path.exists():
            log.warning("DAG3 - churn 모델 없음, 스코어 갱신 skip")
            return
        model = XGBClassifier()
        model.load_model(str(model_path))
        df["churn_risk_score"] = model.predict_proba(df[CHURN_FEATURES])[:, 1].round(4)
        log.info("update_churn_scores: XGBoost 모델 사용")

    snap_path = OUTPUT_DIR / "raw" / "user_daily_snapshot" / "user_daily_snapshot.parquet"
    if snap_path.exists():
        snap = pd.read_parquet(snap_path)
        score_map = df.set_index("user_id")["churn_risk_score"].to_dict()
        # 최근 14일간 접속이 없는 유저는 예측 대상이 아니라 이미 이탈한 상태이므로 1.0
        snap["churn_risk_score"] = snap["user_id"].map(score_map).fillna(1.0)
        snap.to_parquet(snap_path, index=False)

        bq = bigquery.Client(project=GCP_PROJECT_ID)
        job_config = bigquery.LoadJobConfig(
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
            autodetect=True,
        )
        table_ref = f"{GCP_PROJECT_ID}.{BQ_DATASET}.user_daily_snapshot"
        bq.load_table_from_dataframe(snap, table_ref, job_config=job_config).result()

    log.info(f"DAG3 - 이탈 스코어 갱신 완료: {len(df):,}명 / best={best}")


# ── DAG 정의 ──────────────────────────────────────────────────────────────────
with DAG(
    dag_id="dag3_model_training",
    description="주간 이탈/LTV 모델 재학습 (XGBoost vs LightGBM) → MLflow 비교",
    schedule="0 4 * * 1",
    start_date=datetime(2025, 7, 1),
    catchup=False,
    default_args=DEFAULT_ARGS,
    tags=["weekly", "ml", "mlflow"],
) as dag:

    t1 = PythonOperator(task_id="load_features",      python_callable=load_features)
    t2 = PythonOperator(task_id="train_churn_model",  python_callable=train_churn_model)
    t3 = PythonOperator(task_id="train_ltv_model",    python_callable=train_ltv_model)
    t4 = PythonOperator(task_id="update_churn_scores", python_callable=update_churn_scores)

    t1 >> [t2, t3] >> t4
