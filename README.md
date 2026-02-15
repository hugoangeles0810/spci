# SPCI - Sequential Predictive Conformal Inference

Implementación del método SPCI propuesto por Chen Xu & Yao Xie (ICML 2023) para intervalos de predicción conformes en series temporales.

Proyecto del curso Machine Learning, Maestría en Ciencia de Datos - UTEC, Ciclo III.

## Setup

```bash
# Crear entorno e instalar dependencias
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

## Uso

```bash
# Entrenamiento y evaluación
python -m src.train

# Tests
pytest tests/

# Linting
ruff check src/
ruff format src/
```

## Datasets

- **Daily Climate (Delhi)**: Datos climáticos diarios (2013–2017)
- **DJIA 30 Stock**: Precios diarios de acciones (2006–2018)
- **Apple Stock Prices**: Precios de AAPL (2015–2020)
