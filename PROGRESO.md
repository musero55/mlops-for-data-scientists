# PROGRESO — MLOps for Data Scientists

## Estado actual (fin de sesión 2026-12-11)
- **Parte 1 — Estructura de proyecto: COMPLETADA ✅** (checkpoint en verde y preguntas de cierre hechas).
- **Dataset:** churn sintético, el mismo que usan las partes 2-5.
- **Siguiente:** Parte 2 (FastAPI + Docker).

## ▶️ Próxima sesión: empezar aquí
1. (Opcional, 15 min) **Mini ejercicio para fijar el flujo notebook → src**: crear en el notebook
   una feature nueva (p. ej. `income / tenure_months`), extraerla yo a `features.py`, añadir/ajustar
   el test, reentrenar y comparar métricas. Variante: probar un umbral de decisión 0,3 en vez de 0,5
   y ver cómo cambian recall y precision.
2. Leer la lección escrita de la **Parte 2** (enlazada en el README raíz) antes de tocar código.
3. Empezar la Parte 2 desde `part-2-fastapi-docker/` con `uv sync`.

Pendiente en VS Code: seleccionar el intérprete
`/home/victor/mlops-for-data-scientists/part-1-project-structure/.venv/bin/python`
(Ctrl+Shift+P → Python: Select Interpreter → Enter interpreter path). Ojo: es `.venv`, no `.env`.

## Resultados del checkpoint de la Parte 1 (2026-12-11)
| Paso | Resultado |
|---|---|
| `uv run scripts/make_raw_data.py` | `data/01_raw/churn.csv`, 2000 filas |
| `uv run scripts/train.py` | `models/model.pkl` (~1,7 KB) |
| `uv run scripts/evaluate.py` | 400 filas de test → accuracy 0,860 · precision 0,795 · recall 0,608 · f1 0,689 |
| `uv run pytest -v` | 3 passed |
| `uv run ruff check .` | All checks passed! |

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

### Sesión 2026-12-11
- **Entrenar vs servir** son dos momentos distintos. Entrenar (`scripts/train.py`) es caro y se hace
  de vez en cuando (mensual o con un lote de datos nuevos). Servir/predecir (*inference*) es barato y
  pasa en cada petición: la API solo carga el `.pkl` y predice, NUNCA reentrena.
- **Artefacto** = el archivo que produce el entrenamiento (`model.pkl`: scaler + coeficientes). Es el
  contrato entre entrenar y servir; a producción va el artefacto, no el código de entrenamiento.
- **Dos `train.py`**: `src/my_ml_project/train.py` = la receta (`train_model(df)`, lógica reutilizable);
  `scripts/train.py` = el botón (trae datos → split → entrena → guarda). Regla: lógica en funciones,
  efectos (leer/escribir archivos, imprimir) en los scripts.
- **`src/` vs `scripts/`**: `src/` es mi mini-librería instalable (se IMPORTA desde notebook, scripts,
  tests y la API); `scripts/` son comandos que se EJECUTAN. Pregunta clave: ¿alguien más reutilizará
  este código? → `src/`.
- **Notebook → src**: el notebook es el taller; solo el camino ganador se CORTA (no copia) a `src/` como
  funciones, y el notebook pasa a importarlas. Los scripts NO copian el notebook: solo encadenan funciones.
- **Inyección de dependencias** (versión simple): `train_model(df)` RECIBE los datos, no va a buscarlos.
  Quien trae los datos es `load_data()` (en mi proyecto: la query SQL a RDS). Por eso se puede testear
  con datos inventados y en CI.
- **Flujo del config**: `config.yaml` → `config.py` (`load_config()`, único sitio que sabe leerlo) →
  `data.py` (rutas, `test_size`, `random_state`) y `src/.../train.py` (`C`, `max_iter`, `random_state`).
  `scripts/train.py` no lee el config directamente.
- **Validation vs test**: validation = elegir hiperparámetros (se mira muchas veces); test = medida
  final (una vez). Aquí no hay tuning → solo train/test. Con tuning: CV sobre train en `tune.py`.
- **Métricas en churn**: accuracy alto (0,86) puede engañar con clases desbalanceadas; recall 0,61 =
  se escapan 4 de cada 10 que se van. Qué métrica importa depende del coste de FP vs FN (lo decide
  negocio). El **umbral** (0,5 por defecto) es decisión de negocio: bajarlo sube recall y baja precision.
- **Tests unitarios** (no de carga): comprueban el CONTRATO de cada función (columnas, forma, 0/1,
  índice), no la calidad del modelo. **Fixture** = preparador de datos que pytest inyecta por el nombre
  del parámetro. **Discovery**: pytest busca archivos `test_*.py` y funciones `test_*` por convención.
- **Linter (ruff)**: lee el código SIN ejecutarlo (imports sin usar, nombres no definidos, estilo).
  Complementa a los tests. Revisa todo el proyecto (`.`) salvo lo excluido (`notebooks/`, `.venv/`).
  `--show-files` para ver qué revisa, `--fix` para arreglar solo.
- **`pyproject.toml` vs `config.yaml`**: pyproject habla del CÓDIGO (dependencias, build, herramientas);
  config habla del EXPERIMENTO (datos, hiperparámetros). Criterio para `dependencies` vs grupos:
  ¿lo necesita `src/` en producción? xgboost → `dependencies`; matplotlib → grupo `notebook`;
  pytest/ruff → `dev`. Se añaden con `uv add` (`--group notebook`, `--dev`), no a mano.
- **Leakage en la API**: si `churned` estuviera en X, en producción esa columna no existe (es lo que
  predecimos) → la API falla o, peor, alguien la rellena con 0 y el modelo es inútil sin dar error.

### Preguntas de cierre Parte 1 — lo que me faltó
- Notebook vs producción: añadir estado oculto, no testeable, diffs ilegibles en git.
- Reproducibilidad: además de librerías + datos + semilla → `uv.lock` (versiones exactas), la misma
  VERSIÓN del CSV, el mismo `config.yaml` y el mismo commit. Y registrar qué combinación produjo cada
  modelo → MLflow (Parte 3).

## Dudas pendientes / repasar
- [x] Repasar el mapa del repo: el repo es una "estantería" con 5 proyectos independientes,
  cada uno con su `pyproject.toml`, `uv.lock`, `.venv` y datos.
- [x] Repasar el flujo `config.yaml → config.py → data.py / train.py`.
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
- `error: Failed to spawn: scripts/evaluate.py — No such file or directory`: lancé el comando desde la
  raíz del repo. Las rutas son relativas a la carpeta actual y `uv run` elige el `.venv` según el
  `pyproject.toml` más cercano → hacer `cd part-1-project-structure`. Truco: mirar el prompt antes.
