"""Métricas dos pilares de risco: discriminação e calibração."""
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import auc, brier_score_loss, roc_curve


def evaluate_model(name: str, y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Calcula AUC, Gini, KS, Brier e calibration-in-the-large."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    return {
        "Modelo": name,
        "AUC": roc_auc,
        "Gini": 2 * roc_auc - 1,
        "KS": float(np.max(tpr - fpr)),
        "Brier Score": brier_score_loss(y_true, y_prob),
        # Calibration-in-the-large: PD média prevista vs. taxa real de default
        "PD Média": float(np.mean(y_prob)),
        "Taxa Real": float(np.mean(y_true)),
    }


def build_metrics_table(predictions: Dict[str, np.ndarray], y_true: np.ndarray) -> pd.DataFrame:
    """Monta a tabela resumo, ordenada por Gini."""
    rows = [evaluate_model(name, y_true, prob) for name, prob in predictions.items()]
    return pd.DataFrame(rows).sort_values("Gini", ascending=False).reset_index(drop=True)
