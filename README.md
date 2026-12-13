# Scorecard de riesgo crediticio

**[Probar la app en línea](https://credit-scorecard-gmnbjzeftbhggekcxdqtdk.streamlit.app/)**

Modelo de calificación de clientes de un banco construido **de principio a fin**: limpieza de datos, binning con WoE/IV, regresión logística, evaluación (AUC, KS, calibración), conversión a **tabla de puntajes** y una **app en Streamlit** donde se ingresan los datos de un cliente y se obtiene su puntaje y su probabilidad de impago.

Dataset: [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) (Kaggle), 150.000 clientes, 6,7% de impago a 2 años.

## Resultados (split estratificado 70/30, semilla 42)

| Métrica | Train | Test |
|---|---|---|
| AUC | 0,853 | 0,853 |
| KS | 0,550 | 0,553 |

- Sin sobreajuste: train y test prácticamente iguales.
- El 10% de clientes más riesgosos concentra el **54,7%** de los impagos; el 30% más riesgoso, el 80,7%.
- Calibración global buena (PD media 6,64% vs 6,68% real), con ligera subestimación en el decil de mayor riesgo (35,0% predicho vs 36,5% real) y sobreestimación en los de menor riesgo.

![Evaluación](reports/evaluation.png)

### Bandas de puntaje (test)

| Puntaje | % de clientes | Impago real |
|---|---|---|
| ≤ 450 | 0,5% | 67,6% |
| 451 – 500 | 2,9% | 52,4% |
| 501 – 550 | 10,8% | 22,1% |
| 551 – 600 | 52,4% | 4,2% |
| 601 – 650 | 33,5% | 0,9% |

La escala es **600 puntos = odds buenos/malos de 50:1, con PDO = 20** (cada 20 puntos duplican los odds). Con esta tabla el puntaje máximo posible es 616.

## Cómo reproducirlo

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Descarga cs-training.csv de Kaggle y colócalo en data/raw/
# 2. Entrena todo el pipeline (genera models/scorecard.json y reports/)
python -m src.train

# 3. Tests
pytest

# 4. App
streamlit run app/streamlit_app.py
```

El repo ya incluye `models/scorecard.json`, así que la app funciona sin reentrenar. Los tests usan datos sintéticos (no necesitan Kaggle); el test con datos reales se omite si el CSV no está.

## Estructura

```
├── data/raw/            # cs-training.csv (no se versiona)
├── src/
│   ├── data.py          # limpieza
│   ├── woe.py           # binning, WoE, IV
│   ├── metrics.py       # AUC, KS, deciles, gráficos
│   ├── scorecard.py     # tabla de puntajes
│   ├── predict.py       # artefactos y puntaje de un cliente
│   └── train.py         # pipeline completo
├── app/streamlit_app.py
├── models/scorecard.json
├── reports/             # IV, tabla de puntajes, deciles, gráfico
└── tests/
```

## Metodología y decisiones

1. **Split antes de todo.** El WoE usa el target, así que se calcula solo con train; las medianas de imputación y el tope de utilización también. La app aplica exactamente las mismas estadísticas a un cliente nuevo.
2. **Limpieza.** Se eliminan 609 duplicados y 1 fila con edad 0. Los códigos **96/98** de las variables de mora no son conteos reales sino códigos del sistema, y esas filas tienen 55% de impago: se convierten en un flag (`mora_codigo_especial`) en lugar de eliminarse. El ingreso nulo (19,8%) se imputa con la mediana de train.
3. **Binning.** Cortes con un árbol de decisión por variable (máx. 6 tramos, mínimo 0,2% de clientes por tramo), reduciendo tramos hasta que el WoE sea monótono. Las variables binarias usan un corte fijo.
4. **Selección de variables.** Se descartan las de IV < 0,02 (`DebtRatio`, `income_missing`), y las que reciben coeficiente positivo (con WoE = ln(buenos/malos) todos deben ser negativos): `NumberRealEstateLoansOrLines`, por correlación con `NumberOfOpenCreditLinesAndLoans`. Quedan 9 variables. Quitarla no cambió el AUC.
5. **Modelo.** Regresión logística prácticamente sin regularización (`C=1e6`), como en un scorecard clásico.
6. **Puntaje.** El intercepto se reparte por igual entre variables y los puntos se redondean a enteros. En la app el puntaje sale de la tabla y la PD del modelo exacto, para no arrastrar el error de redondeo.

## Limitaciones

- Un solo split 70/30, sin validación fuera del tiempo (el dataset no trae fechas). En un banco real sería imprescindible.
- Las variables de mora tienen IV muy alto (0,56–0,85): normal en este dataset, pero en producción habría que descartar fuga de información.
- La conversión puntaje → PD es menos fiable en los extremos (menos de 1% de clientes), por la misma razón de calibración vista en los deciles.
- Los datos provienen de un único dataset público de Kaggle. **Proyecto didáctico, no apto para decisiones reales de crédito.**
