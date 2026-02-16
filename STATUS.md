# Estado del Proyecto SPCI

> Última actualización: 2026-02-15

## Resumen General

El proyecto se encuentra en **fase de experimentación (~85% completado)**. Todos los módulos core están implementados y funcionales: ensemble LOO, estimador QRF, **algoritmo SPCI** y evaluación completa. El pipeline end-to-end (`python -m src.train`) ejecuta SPCI en los **3 datasets** (climate, air_quality, energy) y genera una **comparativa de resultados** con visualizaciones.

## Progreso por Componente

| Módulo | Archivo | Avance | Estado |
|--------|---------|--------|--------|
| Estructura/Config | `pyproject.toml`, `.gitignore`, `configs/default.yaml` | 100% | ✅ Completo |
| Documentación | `AGENTS.md`, `PAPER.md`, `README.md` | 100% | ✅ Completo |
| Datasets (archivos) | `data/` | 100% | ✅ 3 datasets descargados |
| Utilidades | `src/utils.py` | 100% | ✅ `set_seeds`, `pinball_loss` |
| Tests utils | `tests/test_utils.py` | 100% | ✅ 6 tests unitarios |
| Carga de datos | `src/dataset.py` | 100% | ✅ 4 funciones implementadas |
| Ensemble LOO | `src/ensemble.py` | 100% | ✅ `fit`, `predict`, `predict_loo` implementados |
| Estimador QRF | `src/quantile_estimator.py` | 100% | ✅ `fit`, `predict` implementados |
| SPCI (core) | `src/spci.py` | 100% | ✅ `fit`, `predict_interval`, `update`, `run` implementados |
| Evaluación | `src/evaluate.py` | 100% | ✅ Todas las funciones implementadas |
| EnbPI (baseline) | `src/enbpi.py` | 100% | ✅ `fit`, `predict_interval`, `update`, `run` implementados |
| Pipeline | `src/train.py` | 100% | ✅ Multi-dataset, multi-método con comparativa |

## Pasos Completados

### Infraestructura
- [x] Estructura de directorios (`src/`, `tests/`, `configs/`, `data/`, `notebooks/`, `outputs/`)
- [x] `pyproject.toml` con todas las dependencias (numpy, pandas, scikit-learn, quantile-forests, etc.)
- [x] `.gitignore` configurado (excluye `data/`, `outputs/`)
- [x] `configs/default.yaml` con hiperparámetros por defecto

### Documentación
- [x] `AGENTS.md` - Instrucciones del proyecto para el asistente
- [x] `PAPER.md` - Resumen estructurado del paper SPCI (ICML 2023)
- [x] `README.md` - Descripción general del proyecto

### Datos
- [x] Dataset Climate Delhi descargado en `data/`
- [x] Dataset Air Quality (UCI, ciudad italiana) descargado en `data/air_quality/`
- [x] Dataset Energy Consumption (PJM-AEP) descargado en `data/energy/`

### Código funcional
- [x] `src/utils.py` - `set_seeds(seed)` y `pinball_loss(residuals, alpha)` completamente implementados
- [x] `src/evaluate.py` - `coverage()`, `average_width()`, `plot_intervals()`, `conditional_coverage()` implementados
- [x] `src/train.py` - Pipeline completo (`load_config`, `main`) que orquesta todo el flujo
- [x] `tests/test_utils.py` - 6 tests unitarios (reproducibilidad de seeds, pinball loss)

### EnbPI (Baseline)
- [x] `EnbPI.fit(X_train, Y_train)` - Entrena ensemble, calcula residuos LOO, guarda últimos w
- [x] `EnbPI.predict_interval(X_t)` - Intervalo simétrico con `np.quantile(|residuos[-w:]|, 1-α)`
- [x] `EnbPI.update(Y_t, Y_pred)` - Actualiza historial de residuos
- [x] `EnbPI.run(X_test, Y_test)` - Loop secuencial completo sobre test set
- [x] Pipeline multi-método: `train.py` ejecuta SPCI + EnbPI por dataset con deepcopy del ensemble
- [x] Plots comparativos: barras agrupadas por método, cobertura condicional con estilos de línea

### Algoritmo SPCI (Algorithm 1)
- [x] `SPCI.fit(X_train, Y_train)` - Entrena ensemble, calcula residuos LOO, construye features de ventana deslizante, entrena QRF
- [x] `SPCI.predict_interval(X_t)` - Genera intervalo con optimización de β via grid search (100 pts)
- [x] `SPCI.update(Y_t, Y_pred)` - Actualiza historial de residuos
- [x] `SPCI.run(X_test, Y_test)` - Loop secuencial completo sobre test set

### Resultados comparativos SPCI vs EnbPI (3 datasets)

| Dataset | Método | Cobertura | Width/Std | Cond. Cov. Std |
|---------|--------|-----------|-----------|----------------|
| climate | **SPCI** | 83.9% | **0.72** | 0.078 |
| climate | EnbPI | 84.1% | 1.23 | 0.064 |
| air_quality | **SPCI** | 82.2% | **0.67** | 0.056 |
| air_quality | EnbPI | 85.1% | 1.20 | 0.012 |
| energy | **SPCI** | 84.4% | **1.12** | 0.043 |
| energy | EnbPI | 86.1% | 1.22 | 0.016 |

- Target de cobertura: 90% (α=0.1)
- SPCI produce intervalos significativamente más estrechos (Width/Std menor) que EnbPI en todos los datasets
- EnbPI tiene cobertura condicional más uniforme (menor Cond. Cov. Std) gracias a intervalos simétricos más amplios
- Plots individuales: `outputs/{dataset}_{method}_intervals.png`
- Plot comparativo: `outputs/comparison_metrics.png`
- Cobertura condicional: `outputs/comparison_conditional_coverage.png`

> **Nota**: Se reemplazaron los datasets financieros (stock_djia, apple) por air_quality y energy, que tienen patrones temporales más fuertes y se alinean mejor con los datasets del paper (wind, solar, electricity). La cobertura mejoró significativamente: de 16-49% a 82-84% en los 3 datasets.

### Módulos completados previamente
- [x] `src/dataset.py` - 4 funciones de carga/preprocesamiento (climate, air_quality, energy, prepare_time_series)
- [x] `src/ensemble.py` - `fit()`, `predict()`, `predict_loo()` (bootstrap LOO con fallback)
- [x] `src/quantile_estimator.py` - `fit()`, `predict()` (wrapper QRF)

## Pasos Pendientes (orden de prioridad)

### ~~1. Carga de datos - `src/dataset.py`~~ ✅
### ~~2. Ensemble LOO - `src/ensemble.py`~~ ✅
### ~~3. Estimador de cuantiles - `src/quantile_estimator.py`~~ ✅
### ~~4. Algoritmo SPCI - `src/spci.py`~~ ✅
### ~~5. Evaluación restante - `src/evaluate.py`~~ ✅

### 6. Tests unitarios
- [x] Tests para `src/utils.py` - 6 tests (`tests/test_utils.py`)
- [x] Tests para `src/dataset.py` - 22 tests (`tests/test_dataset.py`)
- [x] Tests para `src/quantile_estimator.py` - 8 tests (`tests/test_quantile_estimator.py`)
- [ ] Tests para `src/ensemble.py`
- [ ] Tests para `src/spci.py`
- [ ] Tests para `src/enbpi.py`
- [ ] Tests para `src/evaluate.py`

### 7. Experimentación
- [x] Ejecución de SPCI en los 3 datasets
- [x] Análisis de resultados (cobertura, ancho de intervalos, conditional coverage)
- [x] Visualizaciones comparativas (barras de métricas + cobertura condicional)
- [x] Comparación con baseline EnbPI (Xu & Xie, 2021)
- [x] Notebook de documentación SPCI (`notebooks/spci_documentation.ipynb`) - Documenta implementación, muestra código dinámico con `inspect.getsource()`, ejecuta pipeline en 3 datasets, compara SPCI vs EnbPI

## Dependencias entre Componentes

```
dataset.py ──────┐
                  ├──► ensemble.py ──► quantile_estimator.py ──► spci.py ──► train.py
utils.py ────────┘                                                              │
                                                                                ▼
                                                                          evaluate.py
```
