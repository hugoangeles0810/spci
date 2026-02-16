# Proyecto 1 - Machine Learning (Maestría UTEC, Ciclo III)

## Descripción

Implementación del método **SPCI (Sequential Predictive Conformal Inference)** propuesto en el paper `2212.03463v3.pdf` (Chen Xu, Yao Xie - ICML 2023). SPCI es un algoritmo de conformal prediction libre de distribución para series temporales que explota la dependencia temporal entre residuos de predicción mediante regresión de cuantiles (QRF).

El proyecto implementa SPCI y lo evalúa con **3 datasets de series temporales de Kaggle** (climate, air quality, energy consumption). Es académico y forma parte del curso de Machine Learning.

> Ver [`PAPER.md`](PAPER.md) para un resumen estructurado del paper.

> Ver [`STATUS.md`](STATUS.md) para el estado actual del proyecto. **Actualizar `STATUS.md` cada vez que se hagan progresos en el proyecto** (implementación de módulos, tests, correcciones, etc.).

## Datasets

| Dataset | Fuente Kaggle | Descripción | Target |
|---|---|---|---|
| Daily Climate (Delhi) | `sumanthvrao/daily-climate-time-series-data` | Datos climáticos diarios de Delhi, India (2013–2017). Cols: `meantemp`, `humidity`, `wind_speed`, `meanpressure` | `meantemp` |
| Air Quality (UCI) | `fedesoriano/air-quality-data-set` | Datos horarios de calidad del aire de una ciudad italiana (~9,357 registros). Cols: `CO(GT)`, `PT08.S1-S5`, `T`, `RH`, `AH` | `CO(GT)` |
| Energy Consumption (PJM-AEP) | `robikscube/hourly-energy-consumption` | Consumo energético horario resampleado a diario (~5,000 registros). Features temporales: `day_of_week`, `month`, `lag_1`, `lag_7` | `consumption` |

## Stack Tecnológico

- **Lenguaje**: Python 3.11+
- **Gestor de paquetes**: [UV](https://docs.astral.sh/uv/) (reemplazo rápido de pip/venv)
- **Formato/Linting**: Ruff

## Dependencias Principales

| Librería | Uso |
|---|---|
| `numpy` | Operaciones numéricas y álgebra lineal |
| `pandas` | Manipulación de datos tabulares |
| `scikit-learn` | Modelos de ML, métricas, pipelines, preprocesamiento |
| `quantile-forests` | Quantile Regression Forest (QRF) - componente central de SPCI |
| `scipy` | Optimización y funciones científicas |
| `matplotlib` | Visualización y gráficos |
| `seaborn` | Visualización estadística |
| `tqdm` | Barras de progreso |
| `jupyter` | Notebooks para experimentación |

## Estructura del Proyecto

```
Proyecto1/
├── CLAUDE.md
├── PAPER.md                # Resumen estructurado del paper SPCI
├── STATUS.md               # Estado y progreso del proyecto (mantener actualizado)
├── pyproject.toml
├── README.md
├── 2212.03463v3.pdf        # Paper de referencia (ICML 2023)
├── src/                    # Código fuente principal
│   ├── __init__.py
│   ├── spci.py             # Algoritmo SPCI (Algorithm 1 del paper)
│   ├── quantile_estimator.py  # Estimador de cuantiles (QRF wrapper)
│   ├── ensemble.py         # LOO ensemble predictors
│   ├── train.py            # Loop de entrenamiento y predicción secuencial
│   ├── evaluate.py         # Evaluación: cobertura, ancho de intervalos, métricas
│   ├── dataset.py          # Carga y preprocesamiento de datos (climate, air_quality, energy)
│   └── utils.py            # Utilidades generales
├── notebooks/              # Notebooks de experimentación
├── configs/                # Archivos de configuración/hiperparámetros
├── data/                   # Datasets (no se sube a git)
├── outputs/                # Checkpoints, logs, resultados
└── tests/                  # Tests unitarios
```

## Comandos

```bash
# Crear entorno virtual e instalar dependencias
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Ejecutar entrenamiento
python -m src.train

# Ejecutar tests
pytest tests/

# Linting y formato
ruff check src/
ruff format src/
```

## Convenciones

- Idioma del código: **inglés** (variables, funciones, clases, docstrings)
- Idioma de documentación/comentarios: **español** cuando sea para contexto académico
- Tipado: usar type hints en funciones públicas
- Docstrings: estilo Google
- Commits: mensajes descriptivos en español
- Reproducibilidad: fijar seeds aleatorias (`np.random.seed`, `random.seed`)
- Configuración: usar archivos YAML o dataclasses para hiperparámetros, no hardcodear valores

## Notas

- El directorio `data/` y `outputs/` deben estar en `.gitignore`
- Los notebooks son para exploración; el código final va en `src/`
- Documentar decisiones de diseño y resultados de experimentos
- **Actualizar `STATUS.md`** tras cada progreso significativo (módulos implementados, tests añadidos, bugs corregidos)
