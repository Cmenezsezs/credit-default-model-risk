"""Geração do dataset sintético de crédito."""
from typing import Tuple

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from .config import Config

Split = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def generate_credit_data(cfg: Config) -> Split:
    """Gera dados que mimetizam uma carteira de crédito.

    Características:
    - Desbalanceamento: maioria adimplente (classe 0), minoria em default (classe 1).
    - Ruído: a relação entre variáveis e risco nunca é perfeita.
    - Variáveis redundantes: simulam a multicolinearidade típica de crédito.

    Retorna
    -------
    X_train, X_test, y_train, y_test
    """
    X, y = make_classification(
        n_samples=cfg.n_samples,
        n_features=cfg.n_features,
        n_informative=cfg.n_informative,
        n_redundant=cfg.n_redundant,
        weights=[1 - cfg.default_rate, cfg.default_rate],
        random_state=cfg.seed,
    )
    return train_test_split(
        X, y, test_size=cfg.test_size, stratify=y, random_state=cfg.seed
    )
