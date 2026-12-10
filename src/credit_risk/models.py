"""Construção, treino e calibração dos modelos."""
from typing import Dict

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from .config import Config


def build_logistic_regression(cfg: Config) -> LogisticRegression:
    """Benchmark 'white-box': interpretável e estável."""
    return LogisticRegression(
        solver="liblinear",
        class_weight="balanced" if cfg.use_class_weights else None,
        random_state=cfg.seed,
    )


def build_xgboost(cfg: Config, y_train: np.ndarray) -> XGBClassifier:
    """Challenger 'black-box' baseado em Gradient Boosting."""
    # Razão Bons/Maus para compensar o desbalanceamento
    ratio = float(np.sum(y_train == 0)) / np.sum(y_train == 1)

    return XGBClassifier(
        n_estimators=cfg.xgb_n_estimators,
        max_depth=cfg.xgb_max_depth,          # limita overfitting
        learning_rate=cfg.xgb_learning_rate,  # LR baixo p/ generalização
        scale_pos_weight=ratio if cfg.use_class_weights else 1.0,
        eval_metric="logloss",
        random_state=cfg.seed,
    )


def train_models(cfg: Config, X_train, y_train) -> Dict[str, BaseEstimator]:
    """Treina os modelos concorrentes e, opcionalmente, a versão calibrada do XGBoost."""
    models: Dict[str, BaseEstimator] = {}

    lr = build_logistic_regression(cfg).fit(X_train, y_train)
    models["Logistic Regression"] = lr

    xgb = build_xgboost(cfg, y_train).fit(X_train, y_train)
    models["XGBoost"] = xgb

    if cfg.calibrate:
        # Calibração isotônica com validação cruzada (evita calibrar no próprio treino)
        xgb_cal = CalibratedClassifierCV(
            estimator=build_xgboost(cfg, y_train),
            method="isotonic",
            cv=cfg.calibration_cv,
        ).fit(X_train, y_train)
        models["XGBoost + Isotonic"] = xgb_cal

    return models
