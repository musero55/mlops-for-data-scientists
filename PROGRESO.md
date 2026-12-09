# PROGRESO — MLOps for Data Scientists

## Estado actual (fin de sesión 2026-12-09)
- **Parte actual:** Parte 1 — Estructura de proyecto (opción A "express": Claude
  implementó los stubs; yo los leo y ejecuto el checkpoint).
- **Dataset elegido:** churn sintético (opción A), el mismo que usan las partes 2-5.
- **Código escrito y SIN EJECUTAR todavía.** Lo primero de la próxima sesión es el checkpoint.

## ▶️ Próxima sesión: empezar aquí
Desde `part-1-project-structure/`:
1. `uv run scripts/make_raw_data.py` → debe aparecer `data/01_raw/churn.csv` (abrirlo y mirarlo)
2. `uv run scripts/train.py` → crea `models/model.pkl`
3. `uv run scripts/evaluate.py` → accuracy ~0.8 sobre el test split
4. `uv run pytest` → 3 passed
5. `uv run ruff check .` → All checks passed!
6. Preguntas de cierre de la Parte 1 (tipo entrevista).
7. Pasar a la **Parte 2 (FastAPI + Docker)**, que es lo que más me interesa: desplegar.

Pendiente en VS Code: seleccionar el intérprete
`/home/victor/mlops-for-data-scientists/part-1-project-structure/.venv/bin/python`
(Ctrl+Shift+P → Python: Select Interpreter → Enter interpreter path). Ojo: es `.venv`, no `.env`.

## Qué se hizo en la Parte 1
| Archivo | Para qué |
|---|---|
| `scripts/make_raw_data.py` | Simula la fuente externa: genera `data/01_raw/churn.csv` |
| `src/my_ml_project/config.py` | Lee `config/config.yaml` desde un único sitio |
| `config/config.yaml` | Rutas, semilla, `test_size`, hiperparámetros (`C`, `max_iter`) |
| `src/my_ml_project/data.py` | `load_data()` lee el CSV y valida columnas; `split_data()` hace un split train/test reproducible |
| `src/my_ml_project/features.py` | Separa X (`age`, `income`, `tenure_months`) e y (`churned`) |
| `src/my_ml_project/train.py` | `Pipeline(StandardScaler → LogisticRegression)` |
| `src/my_ml_project/predict.py` | Devuelve una Series de 0/1 con el mismo índice que X |
| `scripts/train.py` / `evaluate.py` | Entrenan con el train split / evalúan con el test split |
| `tests/test_pipeline.py` | Tests con datos en memoria (no dependen del CSV → valen para CI) |

## Conceptos clave aprendidos
- **Estado oculto** del notebook: celdas fuera de orden, variables fantasma → producción usa scripts.
- **Reproducibilidad** = código + versión de los datos + semilla + versión de Python + config.
- `requirements.txt` = lista de paquetes. `pyproject.toml` = ficha completa del proyecto
  (dependencias con rangos, grupos dev/notebook, build system, config de ruff).
  `uv.lock` = lo que se resolvió (versiones exactas + hashes). Producción: `uv sync --frozen`.
- **`uv sync`**: crea `.venv`, instala lo del lock (+ grupo dev), instala mi paquete en modo
  editable y quita lo que sobra.
- **`uv run`**: ejecuta con el Python del `.venv` del proyecto en el que estoy (por eso hay que
  estar dentro de la carpeta de la parte). Evita olvidarse de activar el entorno.
- **Layout `src/`**: obliga a instalar el paquete → pruebo el código igual que en producción.
- **Stub**: función con firma y docstring pero sin implementar (`raise NotImplementedError`).
- **Entry point fino**: `scripts/train.py` solo orquesta; la lógica vive en `src/`.
- **Flujo notebook → producción**: exploro en el notebook → la función buena pasa a `src/` →
  el notebook la importa y los scripts también. Una sola versión de cada función.
- **Smoke test**: el test de import solo dice que el paquete se instala. Verde ≠ correcto.
- **Datos fuera de git** (`.gitignore`: `data/**`). `01_raw` es inmutable.
- **Data leakage**: evaluar con los datos de entrenamiento infla las métricas → split train/test
  con la misma semilla en train.py y evaluate.py.
- **Training-serving skew**: el scaler va DENTRO del Pipeline, así el `.pkl` lo lleva y la API
  no puede olvidarse de escalar.
- **Config**: el config dice qué VOY a entrenar; el tracking (MLflow, Parte 3) dice qué ENTRENÉ.
- **Tuning (Optuna/GridSearch)**: mejor en un script (`scripts/tune.py`) que en el notebook; los
  mejores params acaban en el config. No copiar números a mano sin registro.

## Dudas pendientes / repasar
- [ ] Repasar el mapa del repo: el repo es una "estantería" con 5 proyectos independientes,
  cada uno con su `pyproject.toml`, `uv.lock`, `.venv` y datos.
- [ ] Repasar el flujo `config.yaml → config.py → data.py / train.py`.
- [ ] Entender bien `uv run` frente a activar el entorno (`source .venv/bin/activate`).
- [ ] Ver en la Parte 3 cómo MLflow registra los params de cada entrenamiento (y los trials de Optuna).

## Ideas para el proyecto final
Adaptar la plantilla de la Parte 1 a mi proyecto existente con SQL (BD en Amazon RDS).
**Pregunta pendiente:** ¿el RDS es Postgres o MySQL?
- Queries `.sql` en una carpeta `sql/`; `load_data()` ejecuta la query (SQLAlchemy + `pd.read_sql`).
- Host, puerto y nombre de la BD en `config.yaml`. **Credenciales NUNCA en git**: `.env`
  (en .gitignore) en local, y secrets (GitHub Secrets / gestor del cloud) en CI y producción.
- Para que otros lo ejecuten sin acceso a mi RDS: **Docker Compose** con la BD en un
  contenedor + `db/init/01_schema.sql` y `02_seed.sql` (muestra pequeña, sin datos personales).
- Datos completos fuera de git: GitHub Releases / Hugging Face / S3 (cuesta egress) + un
  `scripts/download_data.py` que compruebe un checksum. DVC si los datos cambian a menudo.
- El mismo código sirve contra el contenedor o contra RDS: solo cambian las variables de entorno.

## Errores y cómo los resolví
- Confundí `.venv` con `.env` al buscar el intérprete de Python en VS Code.
