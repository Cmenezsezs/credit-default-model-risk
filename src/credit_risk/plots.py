"""Painel visual de validação de risco."""
from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import auc, roc_curve


def set_style() -> None:
    """Estilo para gráficos acadêmicos."""
    plt.style.use("seaborn-v0_8-whitegrid")
    sns.set_context("talk")


def plot_risk_dashboard(
    predictions: Dict[str, np.ndarray],
    y_true: np.ndarray,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """ROC (discriminação), calibração (reliability plot) e densidade de scores."""
    set_style()
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(2, 2)
    ax_roc = fig.add_subplot(gs[0, 0])
    ax_cal = fig.add_subplot(gs[0, 1])
    ax_dist = fig.add_subplot(gs[1, :])

    for name, y_prob in predictions.items():
        # ROC
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        gini = 2 * auc(fpr, tpr) - 1
        ax_roc.plot(fpr, tpr, lw=2, label=f"{name} (Gini={gini:.2f})")

        # Calibração
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
        ax_cal.plot(prob_pred, prob_true, marker="o", linewidth=1, label=name)

        # Distribuição dos scores
        sns.kdeplot(y_prob, ax=ax_dist, fill=True, alpha=0.3, label=name, clip=(0, 1))

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax_roc.set_title("Poder de Discriminação (Curva ROC)", fontsize=16)
    ax_roc.set_xlabel("Taxa de Falsos Positivos")
    ax_roc.set_ylabel("Taxa de Verdadeiros Positivos")
    ax_roc.legend(loc="lower right")

    ax_cal.plot([0, 1], [0, 1], "k:", lw=2, label="Perfeitamente Calibrado")
    ax_cal.set_title("Confiabilidade da Probabilidade (Calibration Plot)", fontsize=16)
    ax_cal.set_xlabel("Probabilidade Predita (Média)")
    ax_cal.set_ylabel("Fração de Positivos (Real)")
    ax_cal.legend(loc="lower right")

    ax_dist.set_title("Densidade das Probabilidades Preditas (Concentração de Risco)", fontsize=16)
    ax_dist.set_xlabel("Probabilidade de Default")
    ax_dist.set_xlim(0, 1)
    ax_dist.legend()

    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
