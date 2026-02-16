# Estado del Proyecto SPCI

> Última actualización: 2026-02-15

## Resumen General

El proyecto se encuentra en **fase de implementación (~45-50% completado)**. La estructura del proyecto, configuración, documentación y módulos esqueleto están listos. Los módulos de utilidades, evaluación parcial, carga de datos, **ensemble LOO** y **estimador QRF** funcionan. El algoritmo core restante (SPCI) está definido como interfaz pero **no implementado** (`NotImplementedError`).

## Progreso por Componente

| Módulo | Archivo | Avance | Estado |
|--------|---------|--------|--------|
| Estructura/Config | `pyproject.toml`, `.gitignore`, `configs/default.yaml` | 100% | ✅ Completo |
| Documentación | `CLAUDE.md`, `PAPER.md`, `README.md` | 100% | ✅ Completo |
| Datasets (archivos) | `data/` | 100% | ✅ 3 datasets descargados |
| Utilidades | `src/utils.py` | 100% | ✅ `set_seeds`, `pinball_loss` |
| Tests utils | `tests/test_utils.py` | 100% | ✅ 6 tests unitarios |
| Carga de datos | `src/dataset.py` | 100% | ✅ 4 funciones implementadas |
| Ensemble LOO | `src/ensemble.py` | 100% | ✅ `fit`, `predict`, `predict_loo` implementados |
| Estimador QRF | `src/quantile_estimator.py` | 100% | ✅ `fit`, `predict` implementados |
| SPCI (core) | `src/spci.py` | 5% | ❌ Constructor OK, 4 métodos pendientes |
| Evaluación | `src/evaluate.py` | 75% | ⚠️ Falta `conditional_coverage` |
| Pipeline | `src/train.py` | 90% | ⚠️ Funcional, depende de módulos core |

## Pasos Completados

### Infraestructura
- [x] Estructura de directorios (`src/`, `tests/`, `configs/`, `data/`, `notebooks/`, `outputs/`)
- [x] `pyproject.toml` con todas las dependencias (numpy, pandas, scikit-learn, quantile-forests, etc.)
- [x] `.gitignore` configurado (excluye `data/`, `outputs/`)
- [x] `configs/default.yaml` con hiperparámetros por defecto

### Documentación
- [x] `CLAUDE.md` - Instrucciones del proyecto para el asistente
- [x] `PAPER.md` - Resumen estructurado del paper SPCI (ICML 2023)
- [x] `README.md` - Descripción general del proyecto

### Datos
- [x] Dataset Climate Delhi descargado en `data/`
- [x] Dataset DJIA 30 Stock descargado en `data/`
- [x] Dataset Apple Stock descargado en `data/`

### Código funcional
- [x] `src/utils.py` - `set_seeds(seed)` y `pinball_loss(residuals, alpha)` completamente implementados
- [x] `src/evaluate.py` - `coverage()`, `average_width()`, `plot_intervals()` implementados
- [x] `src/train.py` - Pipeline completo (`load_config`, `main`) que orquesta todo el flujo
- [x] `tests/test_utils.py` - 6 tests unitarios (reproducibilidad de seeds, pinball loss)

### Esqueletos/Interfaces
- [x] Todas las clases y funciones core definidas con firmas, type hints y docstrings
- [x] Constructores de `SPCI`, `LOOEnsemblePredictor`, `QuantileEstimator` implementados
- [x] `src/ensemble.py` - `fit()`, `predict()`, `predict_loo()` completamente implementados (bootstrap LOO con fallback)

## Pasos Pendientes (orden de prioridad)

### ~~1. Carga de datos - `src/dataset.py`~~ ✅
- [x] `load_climate(data_dir)` - Cargar y preprocesar datos climáticos de Delhi
- [x] `load_stock_djia(data_dir, ticker)` - Cargar datos de una acción DJIA
- [x] `load_apple(data_dir)` - Cargar datos de Apple stock
- [x] `prepare_time_series(df, target_col, feature_cols, train_ratio)` - Crear features temporales y split train/test

### ~~2. Ensemble LOO - `src/ensemble.py`~~ ✅
- [x] `LOOEnsemblePredictor.fit(X, y)` - Entrenar B modelos bootstrap
- [x] `LOOEnsemblePredictor.predict(X)` - Predicción promedio del ensemble
- [x] `LOOEnsemblePredictor.predict_loo(X, y)` - Predicciones LOO para residuos

### ~~3. Estimador de cuantiles - `src/quantile_estimator.py`~~ ✅
- [x] `QuantileEstimator.fit(X, y)` - Entrenar Quantile Regression Forest (validación de inputs, marca _is_fitted)
- [x] `QuantileEstimator.predict(X, quantiles)` - Predecir cuantiles condicionales (soporta list y ndarray)

### 4. Algoritmo SPCI - `src/spci.py`
- [ ] `SPCI.fit(X_train, Y_train)` - Fase de entrenamiento (Algorithm 1, offline)
- [ ] `SPCI.predict_interval(X_t)` - Generar intervalo de predicción para t+1
- [ ] `SPCI.update(Y_t, Y_pred)` - Actualizar residuos y re-entrenar QRF
- [ ] `SPCI.run(X_test, Y_test)` - Loop secuencial completo (Algorithm 1, online)

### 5. Evaluación restante - `src/evaluate.py`
- [ ] `conditional_coverage(Y_true, lower, upper, n_bins)` - Cobertura condicional por segmentos

### 6. Tests unitarios
- [x] Tests para `src/dataset.py` - 18 tests (✅ all passing)
- [ ] Tests para `src/ensemble.py`
- [x] Tests para `src/quantile_estimator.py` - 8 tests (✅ all passing)
- [ ] Tests para `src/spci.py`
- [ ] Tests para `src/evaluate.py` (conditional_coverage)

### 7. Experimentación
- [ ] Notebook de exploración por dataset
- [ ] Ejecución de SPCI en los 3 datasets
- [ ] Análisis de resultados (cobertura, ancho de intervalos)
- [ ] Comparación con baselines (EnbPI, AdaptiveCI, split conformal)
- [ ] Visualizaciones finales

## Dependencias entre Componentes

```
dataset.py ──────┐
                  ├──► ensemble.py ──► quantile_estimator.py ──► spci.py ──► train.py
utils.py ────────┘                                                              │
                                                                                ▼
                                                                          evaluate.py
```

**Orden de implementación recomendado:**
1. `dataset.py` (sin dependencias internas)
2. `ensemble.py` (usa datos de dataset)
3. `quantile_estimator.py` (usa residuos del ensemble)
4. `spci.py` (integra ensemble + QRF)
5. `evaluate.py` (completa conditional_coverage)
6. Tests y notebooks
