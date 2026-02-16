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

### Script

```bash
# Entrenamiento y evaluación (todos los datasets)
python -m src.train

# Tests
pytest tests/

# Linting
ruff check src/
ruff format src/
```

### Notebook

El notebook [`notebooks/spci_documentation.ipynb`](notebooks/spci_documentation.ipynb) contiene la documentación interactiva completa del proyecto:

- Fundamentos teóricos de SPCI y EnbPI
- Código fuente de cada componente (mostrado dinámicamente con `inspect.getsource()`)
- Exploración y visualización de los 3 datasets
- Ejecución del pipeline completo (SPCI vs EnbPI)
- Tabla comparativa de resultados, gráficos de intervalos, cobertura condicional y conclusiones

## Datasets

- **Daily Climate (Delhi)**: Datos climáticos diarios (2013–2017). Target: `meantemp`
- **Air Quality (UCI)**: Datos horarios de calidad del aire (~9,357 registros). Target: `CO(GT)`
- **Energy Consumption (PJM-AEP)**: Consumo energético horario resampleado a diario (~5,000 registros). Target: `consumption`
