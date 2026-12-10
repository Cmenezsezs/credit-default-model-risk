"""Configurações centralizadas do experimento."""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    # Dados sintéticos
    n_samples: int = 20_000
    n_features: int = 20
    n_informative: int = 12
    n_redundant: int = 4
    default_rate: float = 0.10  # 10% de default (realista p/ varejo/cartões)
    test_size: float = 0.30
    seed: int = 42

    # Tratamento do desbalanceamento
    # True  -> class_weight='balanced' (LR) e scale_pos_weight (XGB)
    # False -> modelos treinados na distribuição original (PDs mais fiéis)
    use_class_weights: bool = True

    # XGBoost
    xgb_n_estimators: int = 150
    xgb_max_depth: int = 4
    xgb_learning_rate: float = 0.05

    # Calibração (Isotonic Regression via validação cruzada)
    calibrate: bool = False
    calibration_cv: int = 5

    # Saída
    output_dir: Path = Path("outputs")
