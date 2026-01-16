import os
import json
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

from datetime import datetime
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

from MeanClassifier import MeanClassifier


DATA_DIR = os.getenv("DATA_DIR", "./data")
MODELS_DIR = os.path.join(DATA_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def _read_csv_safely(path: str) -> pd.DataFrame:
    # В твоих данных реально: sep=';' и encoding='cp1251'
    # Поэтому читаем так.
    return pd.read_csv(path, sep=";", encoding="cp1251")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # score_shk / credit_sum приходят строками с запятой
    for col in ["score_shk", "credit_sum"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(",", ".", regex=False)
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # tariff_id иногда "1.6" как строка — оставим как категорию
    numeric_cols = ["monthly_income", "credit_month", "credit_count", "overdue_credit_count", "age"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Заполнение пропусков
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].fillna("UNKNOWN")
        else:
            df[col] = df[col].fillna(df[col].median())

    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Пол
    if "gender" in df.columns:
        df["gender_encoded"] = df["gender"].map({"M": 1, "F": 0}).fillna(0.5)

    # Отношения
    if all(c in df.columns for c in ["credit_sum", "monthly_income"]):
        df["credit_to_income"] = df["credit_sum"] / (df["monthly_income"] + 1)
        df["credit_to_income"] = np.clip(df["credit_to_income"], 0, 20)

    if all(c in df.columns for c in ["credit_sum", "credit_month", "monthly_income"]):
        df["debt_burden"] = (df["credit_sum"] / (df["credit_month"] + 1)) / (df["monthly_income"] + 1)
        df["debt_burden"] = np.clip(df["debt_burden"], 0, 10)

    # Логи
    for col in ["monthly_income", "credit_sum"]:
        if col in df.columns:
            df[f"log_{col}"] = np.log1p(df[col] + 1)

    # Просрочки
    if "overdue_credit_count" in df.columns:
        df["has_overdue"] = (df["overdue_credit_count"] > 0).astype(int)

    if "credit_count" in df.columns:
        df["has_credit_history"] = (df["credit_count"] > 0).astype(int)

    # Взаимодействия
    if all(c in df.columns for c in ["age", "monthly_income"]):
        df["age_income_interaction"] = df["age"] * np.log1p(df["monthly_income"] + 1)

    if "score_shk" in df.columns:
        df["score_squared"] = df["score_shk"] ** 2
        df["score_inverse"] = 1 / (df["score_shk"] + 0.01)

    return df


def load_data():
    # Поддержка двух имён файлов
    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")

    if not os.path.exists(train_path):
        alt = os.path.join(DATA_DIR, "credit_train.csv")
        if os.path.exists(alt):
            train_path = alt

    if not os.path.exists(test_path):
        alt = os.path.join(DATA_DIR, "credit_test.csv")
        if os.path.exists(alt):
            test_path = alt

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Не найден train: {train_path}")

    train_df = _read_csv_safely(train_path)
    test_df = _read_csv_safely(test_path) if os.path.exists(test_path) else None

    train_df = create_features(clean_data(train_df))
    if test_df is not None:
        test_df = create_features(clean_data(test_df))

    if "open_account_flg" not in train_df.columns:
        raise ValueError("В train нет целевой колонки open_account_flg")

    X = train_df.drop(columns=["open_account_flg"])
    y = train_df["open_account_flg"].astype(int)

    return X, y, test_df


def train_lightgbm_cv(X_num: np.ndarray, y: pd.Series, n_splits=5):
    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "seed": 42
    }

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    models = []
    scores = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_num, y), start=1):
        X_tr, X_val = X_num[tr_idx], X_num[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

        dtrain = lgb.Dataset(X_tr, label=y_tr)
        dval = lgb.Dataset(X_val, label=y_val)

        model = lgb.train(
            params,
            dtrain,
            valid_sets=[dval],
            num_boost_round=1000,
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(200)]
        )

        pred_val = model.predict(X_val)
        auc = roc_auc_score(y_val, pred_val)

        models.append(model)
        scores.append(float(auc))

        print(f"Fold {fold}: AUC={auc:.4f}")

    return models, scores


def main():
    print("=== TRAIN START ===")
    X, y, test_df = load_data()

    # Категориальные
    cat_cols = [c for c in ["gender", "marital_status", "job_position", "education", "living_region", "tariff_id"] if c in X.columns]
    encoders = {}

    X_enc = X.copy()
    if test_df is not None:
        T_enc = test_df.copy()
    else:
        T_enc = None

    for col in cat_cols:
        le = LabelEncoder()
        combined = X_enc[col].astype(str)
        if T_enc is not None and col in T_enc.columns:
            combined = pd.concat([combined, T_enc[col].astype(str)], axis=0)

        le.fit(combined)
        X_enc[col] = le.transform(X_enc[col].astype(str))
        if T_enc is not None and col in T_enc.columns:
            T_enc[col] = le.transform(T_enc[col].astype(str))

        encoders[col] = le

    # Числовая матрица
    numeric_cols = X_enc.select_dtypes(include=[np.number]).columns.tolist()

    scaler = StandardScaler()
    X_num = scaler.fit_transform(X_enc[numeric_cols].values)

    # LightGBM CV
    lgb_models, cv_scores = train_lightgbm_cv(X_num, y, n_splits=5)
    cv_mean = float(np.mean(cv_scores))
    cv_std = float(np.std(cv_scores))

    # MeanClassifier
    mean_df = X.copy()
    mean_df["target"] = y
    group_cols = [c for c in ["living_region", "job_position", "education"] if c in X.columns]
    if not group_cols:
        group_cols = [X.columns[0]]

    mean_clf = MeanClassifier()
    from sklearn.model_selection import StratifiedKFold
    mean_preds = mean_clf.fit_predict(mean_df, by=group_cols, target="target", cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42))
    mean_auc = float(roc_auc_score(y, mean_preds))

    # Сохранение артефактов
    models_payload = {
        "lightgbm_models": lgb_models,
        "mean_classifier": mean_clf,
        "scaler": scaler,
        "encoders": encoders,
        "feature_columns": numeric_cols,
        "categorical_columns": cat_cols,
        "group_columns": group_cols,
        "target_mean": float(y.mean()),
        "performance": {
            "cv_auc_mean": cv_mean,
            "cv_auc_std": cv_std,
            "mean_classifier_auc": mean_auc,
            "model_weights": {"lightgbm": 0.8, "meanclassifier": 0.2},
            "model_type": "lightgbm+mean"
        },
        "training_info": {
            "train_samples": int(len(X)),
            "features_count": int(len(numeric_cols)),
            "positive_ratio": float(y.mean()),
            "training_date": datetime.now().isoformat()
        },
        "status": "trained"
    }

    models_path = os.path.join(MODELS_DIR, "credit_models.pkl")
    joblib.dump(models_payload, models_path, compress=3)

    meta_path = os.path.join(MODELS_DIR, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(models_payload["performance"], f, ensure_ascii=False, indent=2)

    print("✅ Saved:", models_path)
    print("✅ Saved:", meta_path)
    print("=== TRAIN END ===")


if __name__ == "__main__":
    main()
