import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, Any, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, field_validator

import uvicorn

# =========================
# PATHS
# =========================
#DATA_DIR = os.getenv("DATA_DIR", "./data")  # Для локальной разработки
DATA_DIR = "/data"
MODELS_DIR = os.path.join(DATA_DIR, "models")
MODELS_PATH = os.path.join(MODELS_DIR, "credit_models.pkl")

os.makedirs(MODELS_DIR, exist_ok=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
templates = Jinja2Templates(directory=TEMPLATES_DIR)


# =========================
# LIFESPAN MANAGER
# =========================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Управление жизненным циклом приложения"""
    print("🚀 Запуск приложения...")
    # Загрузка моделей при старте
    load_models()
    yield
    print("👋 Завершение работы...")


# =========================
# FASTAPI INIT
# =========================
app = FastAPI(
    title="Credit Scoring Web + API",
    description="Web форма + API для прогнозирования open_account_flg",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# Pydantic models (Pydantic V2 стиль)
# =========================
class ClientData(BaseModel):
    age: int = Field(..., ge=18, le=100)
    gender: str = Field(..., pattern="^(M|F)$")
    marital_status: str
    education: str
    job_position: str

    monthly_income: float = Field(..., ge=0)
    credit_sum: float = Field(..., ge=1000)
    credit_month: int = Field(..., ge=1, le=360)

    credit_count: int = Field(default=0, ge=0)
    overdue_credit_count: int = Field(default=0, ge=0)
    score_shk: float = Field(..., ge=0, le=1)

    living_region: str
    tariff_id: str

    @field_validator("overdue_credit_count")
    @classmethod
    def check_overdue(cls, v, info):
        values = info.data
        if "credit_count" in values and v > values["credit_count"]:
            raise ValueError("Просрочек не может быть больше общего числа кредитов")
        return v


class PredictionResponse(BaseModel):
    success: bool
    probability: float
    decision: str
    risk_level: str
    details: Dict[str, Any]
    timestamp: str
    request_id: str
    message: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    data_dir: str
    timestamp: str


# =========================
# Global model objects
# =========================
MODELS = None
SCALER = None
ENCODERS = None
FEATURE_COLUMNS = None
TARGET_MEAN = 0.5


def load_models():
    """Загрузка обученных моделей"""
    global MODELS, SCALER, ENCODERS, FEATURE_COLUMNS, TARGET_MEAN

    try:
        if os.path.exists(MODELS_PATH):
            MODELS = joblib.load(MODELS_PATH)
            SCALER = MODELS.get("scaler")
            ENCODERS = MODELS.get("encoders", {})
            FEATURE_COLUMNS = MODELS.get("feature_columns", [])
            TARGET_MEAN = MODELS.get("target_mean", 0.5)
            print(f"✅ Модели загружены из {MODELS_PATH}")
            print(f"   Загружено фич: {len(FEATURE_COLUMNS)}")
            print(f"   Загружено энкодеров: {len(ENCODERS)}")
        else:
            print(f"⚠️  Файл моделей не найден: {MODELS_PATH}")
            print("   Будет использоваться dummy-режим")
            MODELS = None
    except Exception as e:
        print(f"❌ Ошибка загрузки моделей: {e}")
        MODELS = None


def _form_options():
    """Опции для выпадающих списков формы"""
    return {
        "marital_status_options": ["MAR", "SIN", "DIV", "WID"],
        "education_options": ["GRD", "SCH", "UNI", "PHD"],
        "job_position_options": ["UMN", "SPC", "WRK", "MNG"],
        "tariff_options": [
            "01.янв", "01.фев", "01.мар", "01.апр", "01.май", "01.июн",
            "01.июл", "01.авг", "01.сен", "01.окт", "01.ноя", "01.дек"
        ],
    }


def clean_and_feature_engineering(d: Dict[str, Any]) -> Dict[str, Any]:
    """Очистка и генерация фич"""
    x = dict(d)

    # Обработка score_shk (может прийти с запятой)
    if isinstance(x.get("score_shk"), str):
        x["score_shk"] = float(x["score_shk"].replace(",", "."))

    # Кодирование пола
    x["gender_encoded"] = 1 if x.get("gender") == "M" else 0

    # Финансовые отношения
    income = float(x.get("monthly_income", 0))
    credit_sum = float(x.get("credit_sum", 0))
    credit_month = float(x.get("credit_month", 1))

    x["credit_to_income"] = credit_sum / (income + 1)
    x["credit_to_income"] = float(min(max(x["credit_to_income"], 0), 20))

    x["debt_burden"] = (credit_sum / (credit_month + 1)) / (income + 1)
    x["debt_burden"] = float(min(max(x["debt_burden"], 0), 10))

    # Логарифмирование
    x["log_monthly_income"] = float(np.log1p(income + 1))
    x["log_credit_sum"] = float(np.log1p(credit_sum + 1))

    # Просрочки
    overdue = int(x.get("overdue_credit_count", 0))
    credit_count = int(x.get("credit_count", 0))
    x["has_overdue"] = 1 if overdue > 0 else 0
    x["has_credit_history"] = 1 if credit_count > 0 else 0

    # Взаимодействия
    age = int(x.get("age", 30))
    x["age_income_interaction"] = float(age * x["log_monthly_income"])

    # Преобразования скора
    score = float(x.get("score_shk", 0.5))
    x["score_squared"] = float(score ** 2)
    x["score_inverse"] = float(1 / (score + 0.01))

    return x


def encode_categories(x: Dict[str, Any]) -> Dict[str, Any]:
    """Кодирование категориальных признаков"""
    y = dict(x)

    # Список категориальных колонок
    cat_cols = ["gender", "marital_status", "job_position", "education", "living_region", "tariff_id"]

    for col in cat_cols:
        if col in y:
            val = str(y[col])
            if ENCODERS and col in ENCODERS:
                try:
                    y[col] = int(ENCODERS[col].transform([val])[0])
                except Exception:
                    y[col] = 0  # fallback
            else:
                # Если нет энкодеров
                y[col] = int(hash(val) % 1000)

    return y


def make_vector(x: Dict[str, Any]) -> np.ndarray:
    """Создание вектора фич для модели"""
    # Используем список фич из обучения или fallback
    if FEATURE_COLUMNS and len(FEATURE_COLUMNS) > 0:
        cols = FEATURE_COLUMNS
    else:
        # Минимальный набор для dummy-режима
        cols = [
            "age", "gender_encoded", "monthly_income", "credit_sum", "credit_month",
            "credit_count", "overdue_credit_count", "score_shk",
            "credit_to_income", "debt_burden", "log_monthly_income", "log_credit_sum",
            "has_overdue", "has_credit_history", "age_income_interaction",
            "score_squared", "score_inverse"
        ]

    vec = [float(x.get(c, 0.0)) for c in cols]
    return np.array(vec, dtype=float).reshape(1, -1)


def boost_probability(p: float) -> float:
    """Бустинг вероятностей для более либеральных решений"""
    if p < 0.2:
        return p * 2.5  # Сильно увеличиваем очень низкие
    elif p < 0.4:
        return p * 2.0  # Умеренно увеличиваем
    elif p < 0.6:
        return p * 1.5  # Немного увеличиваем
    else:
        return min(p * 1.2, 0.98)  # Ограничиваем сверху


def predict_probability(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Основная функция предсказания"""
    # 1) Очистка и генерация фич
    x = clean_and_feature_engineering(payload)
    x = encode_categories(x)
    vec = make_vector(x)

    # 2) Проверка наличия реальных моделей
    has_real_models = (
            MODELS is not None
            and MODELS.get("status") == "trained"
            and MODELS.get("lightgbm_models")
            and MODELS["lightgbm_models"][0] is not None
    )

    if has_real_models:
        # Масштабирование
        vec_scaled = SCALER.transform(vec) if SCALER is not None else vec

        # Предсказание LightGBM (игнорируем MeanClassifier - он слишком строгий)
        lgb_models = MODELS["lightgbm_models"]
        lgb_pred = float(np.mean([m.predict(vec_scaled)[0] for m in lgb_models]))

        # Применяем бустинг для более либеральных решений
        prob = boost_probability(lgb_pred)

        return {
            "probability": float(min(max(prob, 0.000001), 0.999999)),
            "lgb_pred": lgb_pred,
            "mean_pred": 0.0,  # MeanClassifier не используем
            "using_real_models": True
        }

    # 3) Fallback (dummy режим) - оптимистичный по умолчанию
    prob = 0.7  # Начинаем с хорошей вероятности

    # Корректировки для dummy-режима
    if payload.get("overdue_credit_count", 0) > 0:
        prob -= 0.25
    if payload.get("monthly_income", 0) < 30000:
        prob -= 0.15
    if payload.get("score_shk", 0.5) < 0.4:
        prob -= 0.2
    if payload.get("age", 35) < 25:
        prob -= 0.1
    if payload.get("credit_sum", 0) / (payload.get("monthly_income", 1) + 1) > 10:
        prob -= 0.15

    prob = float(min(max(prob, 0.01), 0.99))

    return {
        "probability": prob,
        "lgb_pred": prob,
        "mean_pred": prob,
        "using_real_models": False
    }


def decisioning(probability: float) -> Dict[str, str]:
    """Принятие решения на основе вероятности (либеральные пороги)"""
    if probability >= 0.4:  # Низкий порог для одобрения
        return {"decision": "APPROVE", "risk_level": "Низкий риск"}
    elif probability >= 0.2:  # Средний порог
        return {"decision": "REVIEW", "risk_level": "Средний риск"}
    else:
        return {"decision": "REJECT", "risk_level": "Высокий риск"}


def recommendation(decision: str) -> str:
    """Рекомендация на основе решения"""
    if decision == "APPROVE":
        return "✅ Рекомендуется одобрение. Низкий риск."
    elif decision == "REVIEW":
        return "⚠️ Требуется дополнительная проверка."
    else:
        return "❌ Рекомендуется отказ. Высокий риск."


# =========================
# WEB ROUTES
# =========================
@app.get("/", response_class=HTMLResponse)
async def root():
    return RedirectResponse(url="/form")


@app.get("/form", response_class=HTMLResponse)
async def web_form(request: Request):
    opts = _form_options()
    return templates.TemplateResponse(
        "form.html",
        {
            "request": request,
            "title": "Credit Scoring — Web Form",
            "models_loaded": bool(MODELS is not None),
            "error": None,
            "form": None,
            **opts
        }
    )


@app.post("/form", response_class=HTMLResponse)
async def web_form_submit(
        request: Request,
        age: int = Form(...),
        gender: str = Form(...),
        marital_status: str = Form(...),
        education: str = Form(...),
        job_position: str = Form(...),
        monthly_income: float = Form(...),
        credit_sum: float = Form(...),
        credit_month: int = Form(...),
        credit_count: int = Form(0),
        overdue_credit_count: int = Form(0),
        score_shk: float = Form(...),
        living_region: str = Form(...),
        tariff_id: str = Form(...)
):
    payload = {
        "age": age,
        "gender": gender,
        "marital_status": marital_status,
        "education": education,
        "job_position": job_position,
        "monthly_income": monthly_income,
        "credit_sum": credit_sum,
        "credit_month": credit_month,
        "credit_count": credit_count,
        "overdue_credit_count": overdue_credit_count,
        "score_shk": score_shk,
        "living_region": living_region,
        "tariff_id": tariff_id,
    }

    # Валидация через Pydantic
    try:
        client = ClientData(**payload)
    except Exception as e:
        opts = _form_options()
        return templates.TemplateResponse(
            "form.html",
            {
                "request": request,
                "title": "Credit Scoring — Web Form",
                "models_loaded": bool(MODELS is not None),
                "error": str(e),
                "form": payload,
                **opts
            }
        )

    # Предсказание
    preds = predict_probability(client.dict())
    p = float(preds["probability"])
    d = decisioning(p)
    msg = recommendation(d["decision"])

    # Формирование ответа
    return templates.TemplateResponse(
        "result.html",
        {
            "request": request,
            "title": "Credit Scoring — Result",
            "probability": round(p, 6),
            "decision": d["decision"],
            "risk_level": d["risk_level"],
            "message": msg,
            "details": {
                "lightgbm_prediction": round(float(preds["lgb_pred"]), 6),
                "mean_classifier_prediction": round(float(preds["mean_pred"]), 6),
                "ensemble_prediction": round(float(p), 6),
                "using_real_models": bool(preds["using_real_models"]),
            },
            "input_json": json.dumps(client.dict(), ensure_ascii=False, indent=2),
            "timestamp": datetime.now().isoformat(),
            "request_id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
        }
    )


# =========================
# API ROUTES
# =========================
@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="healthy",
        models_loaded=bool(MODELS is not None),
        data_dir=DATA_DIR,
        timestamp=datetime.now().isoformat()
    )


@app.post("/api/predict", response_model=PredictionResponse)
async def api_predict(data: ClientData):
    preds = predict_probability(data.dict())
    p = float(preds["probability"])
    d = decisioning(p)
    msg = recommendation(d["decision"])

    return PredictionResponse(
        success=True,
        probability=round(p, 6),
        decision=d["decision"],
        risk_level=d["risk_level"],
        details={
            "lightgbm_prediction": round(float(preds["lgb_pred"]), 6),
            "mean_classifier_prediction": round(float(preds["mean_pred"]), 6),
            "ensemble_prediction": round(float(p), 6),
            "using_real_models": bool(preds["using_real_models"])
        },
        timestamp=datetime.now().isoformat(),
        request_id=datetime.now().strftime("%Y%m%d%H%M%S%f"),
        message=msg
    )


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    print("=" * 50)
    print("🚀 Запуск Credit Scoring Web Application")
    print(f"📁 DATA_DIR: {DATA_DIR}")
    print(f"📁 MODELS_PATH: {MODELS_PATH}")
    print("=" * 50)

    # Загрузка моделей
    load_models()

    # Запуск сервера
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")