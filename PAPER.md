# Sequential Predictive Conformal Inference for Time Series (SPCI)

## 1. Informacion general

| Campo | Detalle |
|---|---|
| **Titulo** | Sequential Predictive Conformal Inference for Time Series |
| **Autores** | Chen Xu, Yao Xie |
| **Afiliacion** | H. Milton Stewart School of Industrial and Systems Engineering, Georgia Institute of Technology |
| **Publicacion** | ICML 2023 (Proceedings of the 40th International Conference on Machine Learning) |
| **arXiv** | [2212.03463v3](https://arxiv.org/abs/2212.03463) |
| **Repositorio** | [github.com/hamrel-cxu/SPCI-code](https://github.com/hamrel-cxu/SPCI-code) |

---

## 2. Resumen (Abstract)

SPCI es un algoritmo de **conformal prediction libre de distribucion** para datos secuenciales (series temporales). A diferencia de metodos CP tradicionales que asumen intercambiabilidad (exchangeability) de los datos, SPCI maneja explicitamente la **no intercambiabilidad** inherente a series temporales. La idea central es re-estimar adaptativamente el cuantil condicional de los scores de no-conformidad (residuos de prediccion), explotando la **dependencia temporal** entre ellos mediante regresion de cuantiles.

---

## 3. Problema que resuelve

- **Cuantificacion de incertidumbre** en prediccion de series temporales sin supuestos distribucionales.
- Los metodos CP clasicos asumen intercambiabilidad, que **no se cumple** en series temporales.
- Los metodos secuenciales existentes (EnbPI, AdaptiveCI, NEX-CP) usan cuantiles empiricos de residuos pasados, pero **no explotan la correlacion serial** entre los residuos.
- Los enfoques de forecasting probabilistico (DeepAR, TFT) requieren supuestos distribucionales y arquitecturas especificas.

---

## 4. Idea principal (SPCI)

SPCI explota la **estructura de feedback** en prediccion secuencial: al predecir un paso adelante, el residuo real se revela inmediatamente despues. La clave es que los residuos recientes contienen informacion sobre los residuos futuros cuando existe correlacion temporal.

**En lugar de usar cuantiles empiricos de residuos pasados**, SPCI:
1. Ajusta un modelo de **regresion de cuantiles** (QRF) sobre los residuos pasados.
2. Usa los `w` residuos mas recientes como features para predecir el cuantil condicional del proximo residuo.
3. Construye intervalos de prediccion basados en estos cuantiles condicionales estimados.

El intervalo de prediccion SPCI tiene la forma:

```
C_{t-1}(X_t) = [f_hat(X_t) + Q_hat_t(beta_hat),  f_hat(X_t) + Q_hat_t(1 - alpha + beta_hat)]
```

donde `Q_hat_t(p)` es el estimador del cuantil condicional y `beta_hat` minimiza el ancho del intervalo.

---

## 5. Conceptos clave

### Conformal Prediction (CP)
Framework libre de distribucion para cuantificacion de incertidumbre. Construye intervalos de prediccion usando scores de no-conformidad sin asumir una distribucion especifica de los datos.

### Non-conformity scores / Residuos de prediccion
Miden que tan diferente es un valor potencial de la respuesta respecto a observaciones existentes. En regresion, tipicamente `epsilon_hat_t = Y_t - Y_hat_t`.

### Exchangeability vs Non-exchangeability
- **Exchangeability**: el orden de las observaciones no importa (se puede permutar sin afectar la distribucion conjunta). Caso i.i.d. es el mas simple.
- **Non-exchangeability**: el orden importa, como en series temporales. Los metodos CP clasicos no aplican directamente.

### Quantile Regression Forest (QRF)
Extension de Random Forest (Meinshausen, 2006) que estima cuantiles condicionales. En SPCI, se usa para estimar el cuantil de residuos futuros dado residuos pasados. Es eficiente porque no depende del nivel de significancia `alpha` al entrenar.

### Marginal vs Conditional coverage
- **Marginal coverage**: `P(Y_t in C_{t-1}(X_t)) >= 1 - alpha` (promedio sobre todas las realizaciones).
- **Conditional coverage**: `P(Y_t in C_{t-1}(X_t) | X_t) >= 1 - alpha` (condicionado en las features observadas). Es mas fuerte y deseable.

### Pinball loss
Funcion de perdida para regresion de cuantiles:
```
L(x, alpha) = alpha * x        si x >= 0
L(x, alpha) = (alpha - 1) * x  si x < 0
```

### Leave-One-Out (LOO) ensemble predictors
Predictores que entrenan `B` modelos bootstrap, donde cada modelo `f_hat_b` se entrena con un subconjunto `S_b` del training set. Para obtener residuos en el training set, se usa `f_hat_t(X_t) = phi({f_hat_b(X_t) : t not in S_b})`, evitando data leakage.

### Feedback structure en prediccion secuencial
En CP secuencial, los residuos pasados se actualizan continuamente con el nuevo residuo `epsilon_hat_{t+1}` a medida que se observan los valores reales. Esta estructura de feedback es la diferencia conceptual clave con CP tradicional.

---

## 6. Algoritmo SPCI (Algorithm 1)

**Entrada**: Datos de entrenamiento `{(X_t, Y_t)}_{t=1}^T`, algoritmo de prediccion `A`, nivel de significancia `alpha`, algoritmo de regresion de cuantiles `Q`.

**Salida**: Intervalos de prediccion `C_{t-1}(X_t)` para `t > T`.

1. **Entrenar predictor y obtener residuos**: Usar `A` con `{(X_t, Y_t)}_{t=1}^T` para obtener `f_hat` y residuos `epsilon_hat`.
2. **Para cada `t > T`** (loop de prediccion):
   1. **Regresion de cuantiles**: Entrenar QRF usando residuos pasados en formato autoregresivo:
      - Features: `X_tilde_{t'} = [epsilon_hat_{t'+w-1}, ..., epsilon_hat_{t'}]` (ventana de `w` residuos).
      - Target: `Y_tilde_{t'} = epsilon_hat_{t'+w}` (siguiente residuo).
   2. **Construir intervalo**: `C_{t-1}(X_t) = [f_hat(X_t) + Q_hat_t(beta_hat), f_hat(X_t) + Q_hat_t(1-alpha+beta_hat)]`.
   3. **Obtener nuevo residuo**: Observar `Y_t` y calcular `epsilon_hat_t = Y_t - f_hat(X_t)`.
   4. **Actualizar residuos**: Agregar `epsilon_hat_t` y remover el mas antiguo (ventana deslizante de tamano `T`).

**Nota**: `beta_hat` se optimiza para minimizar el ancho del intervalo: `beta_hat = argmin_{beta in [0, alpha]} (Q_hat_t(1-alpha+beta) - Q_hat_t(beta))`.

---

## 7. Supuestos (Assumptions)

Los supuestos teoricos son para probar la convergencia del QRF con datos dependientes:

1. **Assumption 1 (Dependencia estacionaria en sentido debil)**: La covarianza de las variables indicadoras de cuantiles solo depende de la diferencia de indices (similar a estacionariedad debil). Ademas, las covarianzas estan uniformemente acotadas por una funcion `g_tilde(k)` con restriccion de crecimiento.

2. **Assumption 2 (Decaimiento de pesos QRF)**: Los pesos `w_t(x)` del QRF decaen linealmente respecto al numero de muestras de entrenamiento.

3. **Assumption 3 (Regularidad de la distribucion condicional)**: Condiciones de regularidad sobre la funcion de cuantil condicional (suavidad, continuidad). Heredado de QRF (Meinshausen, 2006).

4. **Assumption 4 (Regularidad distribucional)**: Supuestos distribucionales sobre la funcion de cuantil condicional (no parametricos). Heredado de QRF (Meinshausen, 2006).

Estos supuestos son **razonablemente suaves**: no asumen forma parametrica particular ni modelo lineal para `Y_t | X_t`.

---

## 8. Resultados teoricos clave

### Proposicion 1: Cobertura marginal finita bajo exchangeability
Cuando los datos son intercambiables (e.g., i.i.d.), SPCI (usando split conformal como caso especial) satisface:
```
P(Y_t in C_{t-1}(X_t)) >= 1 - alpha
```
Garantia exacta de muestra finita, libre de distribucion.

### Teorema 2: Cobertura condicional asintotica mas alla de exchangeability
Bajo los Assumptions 1-4, cuando se usa QRF como estimador de cuantiles y `T -> infinito`:
```
|P(Y_t in C_{t-1}(X_t) | X_t) - (1 - alpha)| -> 0  en probabilidad
```
Este es el resultado principal: SPCI alcanza **cobertura condicional valida asintoticamente** para datos dependientes, sin asumir forma funcional particular de `Y_t | X_t`.

---

## 9. Baselines de comparacion

| Metodo | Tipo | Descripcion breve |
|---|---|---|
| **EnbPI** | CP secuencial | Actualiza residuos empiricos de predictores LOO ensemble durante prediccion |
| **AdaptiveCI** | CP secuencial | Ajusta el nivel de significancia `alpha` basado en cobertura en tiempo real |
| **NEX-CP** | CP general | Re-ponderacion para datos no intercambiables usando distancia TV |
| **DeepAR** | Forecasting probabilistico | Red recurrente autoregresiva que modela distribucion parametrica |
| **TFT** | Forecasting probabilistico | Temporal Fusion Transformer para forecasting multi-horizonte |

---

## 10. Datasets experimentales

| Dataset | Fuente | Descripcion |
|---|---|---|
| **Wind speed** | MISO (Midcontinent Independent System Operator) | Velocidad del viento |
| **Solar radiation** | Downtown Atlanta, Georgia, USA | Radiacion de energia solar |
| **Electricity** | Australia | Precio de electricidad |

---

## 11. Resultados experimentales clave

### Tabla resumen (alpha = 0.1, cobertura objetivo = 0.90)

| Metodo | Wind coverage | Wind width | Electric coverage | Electric width | Solar coverage | Solar width |
|---|---|---|---|---|---|---|
| **SPCI** | **0.95** | **2.65** | **0.93** | **0.22** | **0.91** | **47.61** |
| EnbPI | 0.93 | 6.38 | 0.91 | 0.32 | 0.88 | 48.95 |
| AdaptiveCI | 0.95 | 9.34 | 0.95 | 0.51 | 0.96 | 56.34 |
| NEX-CP | 0.96 | 6.68 | 0.90 | 0.45 | 0.90 | 102.80 |
| DeepAR | 0.95 | 6.86 | 0.91 | 0.62 | 0.92 | 80.23 |
| TFT | 0.92 | 7.56 | 0.95 | 0.66 | 0.93 | 74.82 |

**Hallazgo principal**: SPCI logra intervalos **significativamente mas estrechos** sin perder cobertura, especialmente en wind speed donde el ancho es ~2.5x menor que EnbPI.

---

## 12. Extension multi-step

Para construir `S > 1` intervalos de prediccion simultaneamente, SPCI usa un enfoque **divide-and-conquer**:

1. Se aplica SPCI `S` veces sobre datos de entrenamiento desfasados: `(X_t, Y_{t+s})` para `s = 0, ..., S-1`.
2. Se obtienen `S` estimadores QRF ajustados independientemente.
3. Cada estimador produce el intervalo para el paso `s` correspondiente.

Ventajas sobre EnbPI multi-step:
- Los intervalos SPCI son **adaptativos** (anchos variables segun el indice temporal).
- Los intervalos se ensanchan con el horizonte predictivo, reflejando mayor incertidumbre.
- EnbPI produce intervalos de ancho fijo para cada batch de `S` pasos.

---

## 13. Repositorio oficial

- **URL**: https://github.com/hamrel-cxu/SPCI-code
- **Implementacion QRF**: Usa [sklearn-quantile](https://github.com/jasperroebroek/sklearn-quantile) (Roebroek, 2022).
- **Lenguaje**: Python

---

## 14. Referencias rapidas

| Concepto | Seccion del paper | Referencia bibliografica |
|---|---|---|
| Conformal Prediction (intro) | Sec. 1.1 | Shafer & Vovk, 2008 |
| Split Conformal | Sec. 3.1 | Papadopoulos et al., 2007 |
| EnbPI | Sec. 3.2 | Xu & Xie, 2021b |
| QRF | Sec. 3.3, 4.2 | Meinshausen, 2006 |
| NEX-CP (datos no intercambiables) | Sec. 1.1 | Barber et al., 2022 |
| AdaptiveCI | Sec. 1.1 | Gibbs & Candes, 2021 |
| DeepAR | Sec. 1.1, 5.2 | Salinas et al., 2020 |
| TFT | Sec. 1.1, 5.2 | Lim et al., 2021 |
| Pinball loss | Sec. 3.3 (Eq. 12) | - |
| Cobertura marginal (exchangeable) | Sec. 4.1, Prop. 1 | Papadopoulos et al., 2007 |
| Cobertura condicional (dependiente) | Sec. 4.2, Thm. 2 | Resultado original del paper |
| Multi-step inference | Sec. 5.2, Apendice B.3 | - |
| sklearn-quantile (impl. QRF) | Sec. 3.3 | Roebroek, 2022 |
