#!/usr/bin/env python
"""Validação de modelos de crédito: Regressão Logística vs. XGBoost.

Autor: Clemerson Menezes - PhD | Researcher
Contexto: Model Risk Management (MRM)

Exemplos
--------
    python main.py
    python main.py --calibrate
    python main.py --no-class-weights --calibrate --show
"""
import argparse
import sys
from pathlib import Path

import matplotlib

sys.path.insert(0, str(Path(__file__).parent / "src"))

from credit_risk.config import Config  # noqa: E402
from credit_risk.data import generate_credit_data  # noqa: E402
from credit_risk.metrics import build_metrics_table  # noqa: E402
from credit_risk.models import train_models  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-samples", type=int, default=20_000, help="Número de clientes simulados.")
    p.add_argument("--seed", type=int, default=42, help="Semente de reprodutibilidade.")
    p.add_argument("--calibrate", action="store_true", help="Adiciona XGBoost com calibração isotônica.")
    p.add_argument("--no-class-weights", action="store_true",
                   help="Treina sem class_weight/scale_pos_weight (PDs mais fiéis à taxa real).")
    p.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Pasta de saída.")
    p.add_argument("--show", action="store_true", help="Exibe o gráfico interativamente.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")  # execução headless (CI/servidor)

    from credit_risk.plots import plot_risk_dashboard  # após definir o backend

    cfg = Config(
        n_samples=args.n_samples,
        seed=args.seed,
        calibrate=args.calibrate,
        use_class_weights=not args.no_class_weights,
        output_dir=args.output_dir,
    )

    # 1. Dados
    X_train, X_test, y_train, y_test = generate_credit_data(cfg)
    print("Dataset gerado:")
    print(f"- Treino: {X_train.shape[0]} amostras")
    print(f"- Teste:  {X_test.shape[0]} amostras")
    print(f"- Taxa de default (teste): {y_test.mean():.2%}\n")

    # 2. Modelos
    models = train_models(cfg, X_train, y_train)
    print(f"Modelos treinados: {', '.join(models)}\n")

    # 3. Predições (PD)
    predictions = {name: m.predict_proba(X_test)[:, 1] for name, m in models.items()}

    # 4. Métricas
    metrics_df = build_metrics_table(predictions, y_test)
    print("Tabela resumo de performance:")
    print(metrics_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = cfg.output_dir / "metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    # 5. Painel
    fig_path = cfg.output_dir / "risk_dashboard.png"
    plot_risk_dashboard(predictions, y_test, save_path=fig_path, show=args.show)
    print(f"\nSalvo: {metrics_path} e {fig_path}")


if __name__ == "__main__":
    main()
