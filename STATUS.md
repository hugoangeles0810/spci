# Estado del Proyecto SPCI

> Última actualización: 2026-02-15

## Resumen General

El proyecto se encuentra en **fase de experimentación (~85% completado)**. Todos los módulos core están implementados y funcionales: ensemble LOO, estimador QRF, **algoritmo SPCI** y evaluación completa. El pipeline end-to-end (`python -m src.train`) ejecuta SPCI en los **3 datasets** (climate, stock_djia, apple) y genera una **comparativa de resultados** con visualizaciones.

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
| SPCI (core) | `src/spci.py` | 100% | ✅ `fit`, `predict_interval`, `update`, `run` implementados |
| Evaluación | `src/evaluate.py` | 100% | ✅ Todas las funciones implementadas |
| Pipeline | `src/train.py` | 100% | ✅ Multi-dataset con comparativa |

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
- [x] `src/evaluate.py` - `coverage()`, `average_width()`, `plot_intervals()`, `conditional_coverage()` implementados
- [x] `src/train.py` - Pipeline completo (`load_config`, `main`) que orquesta todo el flujo
- [x] `tests/test_utils.py` - 6 tests unitarios (reproducibilidad de seeds, pinball loss)

### Algoritmo SPCI (Algorithm 1)
- [x] `SPCI.fit(X_train, Y_train)` - Entrena ensemble, calcula residuos LOO, construye features de ventana deslizante, entrena QRF
- [x] `SPCI.predict_interval(X_t)` - Genera intervalo con optimización de β via grid search (100 pts)
- [x] `SPCI.update(Y_t, Y_pred)` - Actualiza historial de residuos
- [x] `SPCI.run(X_test, Y_test)` - Loop secuencial completo sobre test set

### Resultados preliminares (3 datasets)

| Dataset | Cobertura | Ancho promedio | Cond. Cov. Std |
|---------|-----------|----------------|----------------|
| climate | **83.9%** | 5.08 | 0.078 |
| stock_djia | **16.5%** | 2.80 | 0.243 |
| apple | **49.7%** | 2.96 | 0.413 |

- Target de cobertura: 90% (α=0.1)
- Plots individuales: `outputs/{dataset}_intervals.png`
- Plot comparativo: `outputs/comparison_metrics.png`
- Cobertura condicional: `outputs/comparison_conditional_coverage.png`

> **Nota**: La cobertura en datasets financieros (stock_djia, apple) es baja, lo que sugiere la necesidad de ajustar hiperparámetros o features para series con mayor volatilidad.

### Módulos completados previamente
- [x] `src/dataset.py` - 4 funciones de carga/preprocesamiento
- [x] `src/ensemble.py` - `fit()`, `predict()`, `predict_loo()` (bootstrap LOO con fallback)
- [x] `src/quantile_estimator.py` - `fit()`, `predict()` (wrapper QRF)

## Pasos Pendientes (orden de prioridad)

### ~~1. Carga de datos - `src/dataset.py`~~ ✅
### ~~2. Ensemble LOO - `src/ensemble.py`~~ ✅
### ~~3. Estimador de cuantiles - `src/quantile_estimator.py`~~ ✅
### ~~4. Algoritmo SPCI - `src/spci.py`~~ ✅
### ~~5. Evaluación restante - `src/evaluate.py`~~ ✅

### 6. Tests unitarios
- [x] Tests para `src/dataset.py` - 18 tests (✅ all passing)
- [ ] Tests para `src/ensemble.py`
- [x] Tests para `src/quantile_estimator.py` - 8 tests (✅ all passing)
- [ ] Tests para `src/spci.py`
- [ ] Tests para `src/evaluate.py` (conditional_coverage)

### 7. Experimentación
- [x] Ejecución de SPCI en los 3 datasets
- [x] Análisis de resultados (cobertura, ancho de intervalos, conditional coverage)
- [x] Visualizaciones comparativas (barras de métricas + cobertura condicional)
- [ ] Comparación con baselines (EnbPI, AdaptiveCI, split conformal)
- [ ] Notebook de exploración por dataset

## Dependencias entre Componentes

```
dataset.py ──────┐
                  ├──► ensemble.py ──► quantile_estimator.py ──► spci.py ──► train.py
utils.py ────────┘                                                              │
                                                                                ▼
                                                                          evaluate.py
```
