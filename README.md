# Credit Default: Análise de Risco de Modelo (Logistic Regression vs. XGBoost)

**Autor:** Clemerson Menezes, PhD | Researcher
**Contexto:** Validação de Modelos (Model Risk Management, MRM)

Pipeline de validação que compara um modelo linear clássico (Regressão Logística, *benchmark*) com um modelo de ensemble (XGBoost, *challenger*) em dados sintéticos de crédito. A análise vai além da acurácia e avalia os pilares de risco bancário:

| Pilar | O que mede | Métricas / gráfico |
|---|---|---|
| **Discriminação** | Capacidade de ordenar riscos | AUC, Gini, KS, curva ROC |
| **Calibração** | A PD prevista reflete a taxa real de default? (crucial p/ pricing) | Brier, PD média vs. taxa real, reliability plot |
| **Estabilidade** | Comportamento da distribuição das PDs | Densidade (KDE) dos scores |

![Painel de validação](docs/risk_dashboard.png)

## Estrutura

```
credit-default-model-risk/
├── main.py                  # CLI: executa o pipeline completo
├── src/credit_risk/
│   ├── config.py            # Parâmetros do experimento (dataclass)
│   ├── data.py              # Geração dos dados sintéticos
│   ├── models.py            # LR, XGBoost e calibração isotônica
│   ├── metrics.py           # AUC, Gini, KS, Brier, calibration-in-the-large
│   └── plots.py             # Painel ROC + calibração + densidade
├── notebooks/               # Notebook original (Colab)
├── docs/                    # Imagens do README
├── outputs/                 # Artefatos gerados (ignorados pelo git)
└── requirements.txt
```

## Como executar

```bash
git clone https://github.com/<seu-usuario>/credit-default-model-risk.git
cd credit-default-model-risk
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py                                   # configuração original do notebook
python main.py --calibrate                       # adiciona XGBoost + calibração isotônica
python main.py --no-class-weights --calibrate    # sem reponderação de classes
python main.py --help
```

Saídas em `outputs/`: `metrics.csv` e `risk_dashboard.png`.

## Resultados (seed=42, 20.000 clientes, taxa de default no teste = 10,45%)

**Configuração original (`class_weight='balanced'` / `scale_pos_weight`):**

| Modelo | AUC | Gini | KS | Brier | PD média |
|---|---|---|---|---|---|
| XGBoost + Isotonic | 0.951 | 0.902 | 0.794 | 0.040 | 0.105 |
| XGBoost | 0.950 | 0.900 | 0.791 | 0.069 | 0.231 |
| Logistic Regression | 0.868 | 0.737 | 0.588 | 0.141 | 0.318 |

**Sem reponderação de classes (`--no-class-weights`):**

| Modelo | AUC | Gini | KS | Brier | PD média |
|---|---|---|---|---|---|
| XGBoost + Isotonic | 0.954 | 0.907 | 0.804 | 0.038 | 0.104 |
| XGBoost | 0.952 | 0.903 | 0.794 | 0.040 | 0.100 |
| Logistic Regression | 0.861 | 0.722 | 0.573 | 0.068 | 0.103 |

## Principais conclusões

1. **Discriminação:** o XGBoost supera a Regressão Logística por boa margem (Gini ≈ 0,90 vs. ≈ 0,73), pois captura interações não lineares.
2. **A reponderação de classes distorce a calibração, em ambos os modelos.** Com `class_weight='balanced'`, a Regressão Logística prevê PD média de ~32% para uma carteira com 10,5% de default real. Ou seja, **a LR não é "honesta" por natureza**: a calibração nativa só vale quando o modelo é treinado na distribuição original. Para ranking (cut-off) a reponderação é aceitável; para pricing, IFRS 9 e Basel, não.
3. **Sem reponderação, o XGBoost também ficou bem calibrado** neste dataset sintético (PD média 0,100 vs. 0,1045 real), e a LR perdeu apenas em discriminação. O "risco oculto" do XGBoost cru, portanto, depende fortemente da forma como o desbalanceamento é tratado.
4. **Calibração isotônica** (`--calibrate`) corrige a PD média e reduz o Brier sem custo de discriminação. Em produção, é recomendada como camada final sobre o score do XGBoost.

> **Limitação:** os dados são sintéticos (`make_classification`). Conclusões sobre estabilidade temporal (PSI/CSI), *backtesting* e explicabilidade (SHAP, coeficientes) exigem dados reais e ficam como próximos passos.

## Próximos passos sugeridos

- Estabilidade: PSI/CSI entre treino e teste (ou *out-of-time*)
- Explicabilidade: SHAP para o XGBoost vs. coeficientes da LR
- Testes de Hosmer-Lemeshow e intervalos de confiança (bootstrap) para Gini/KS
- Testes unitários (`pytest`) e CI com GitHub Actions

## Licença

MIT, veja [LICENSE](LICENSE).
