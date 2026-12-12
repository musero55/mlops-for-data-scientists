# PROGRESO — MLOps for Data Scientists

## Estado actual (sesión 2026-12-12)
- **Parte 1 — Estructura de proyecto: COMPLETADA ✅**
- **Parte 2 — FastAPI + Docker: PRÁCTICA COMPLETADA ✅** (checkpoint: `/health` y `/predict` responden
  desde el contenedor, llamando desde WSL). Faltan solo las preguntas de cierre (aplazadas).
- **Parte 3 — MLflow: EMPEZANDO.**
- **Objetivo:** MLflow + SageMaker. Plan: P2 → P3 (MLflow a fondo) → módulo extra SageMaker.
- Apuntes visuales: `apuntes/mapa-mlops.html` (ignorado por git vía `.git/info/exclude`).
  Abrir con `explorer.exe apuntes/mapa-mlops.html`.

## ▶️ Próxima sesión: empezar aquí
1. **Parte 3 (MLflow)**: leer la lección y hacer el primer entrenamiento con tracking.
2. **Preguntas de cierre de la Parte 2** (pendientes, contestar sin mirar):
   1. Imagen vs contenedor: ¿cuál crea `docker build` y cuál `docker run`?
   2. Un compañero clona el repo y lanza `docker compose up`; el `.pkl` está en `.gitignore`.
      ¿Falla el build, el arranque o ninguno? ¿Por qué?
   3. Cambio `routes.py`, lanzo `docker compose up -d` y la API responde igual (sin `volumes`).
      ¿Qué ha pasado y cómo se arregla?
   4. `tenure_months: -5` devuelve 200. ¿Por qué no lo frena Pydantic y por qué es peor que un 500?
3. Decidir si quito `volumes` de `compose.yaml` (cómodo en desarrollo, mala práctica en producción).
4. Opcionales: reto `Field(ge=0)` para rechazar `tenure_months` negativos (comprobar antes que −5 da
   200); mover `requests` a dev (`uv remove requests` + `uv add --dev requests`); retoques del
   Dockerfile (`--host 0.0.0.0` explícito, borrar línea de instrucciones, excluir Dockerfile/README
   en `.dockerignore`); limpiar el comentario-enunciado encima de `/health` en `routes.py`.
5. (Opcional, de la P1) mini ejercicio feature nueva notebook → src / umbral 0,3.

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

### Sesión 2026-12-11 (tarde) — Parte 2
- **API**: forma de que otros programas usen el modelo por HTTP sin saber Python. **Endpoint** =
  método + ruta (`POST /predict`, `GET /health`); en FastAPI es una función con decorador.
- **GET** = pedir/leer (sin cuerpo); **POST** = enviar datos en el cuerpo (JSON) para que el servidor
  haga algo. El navegador solo hace GET → `GET /predict` da 405.
- **Códigos HTTP**: 200 OK · 404 ruta no existe · 405 método no permitido · 422 no cumple el esquema ·
  500 error en mi código. 4xx = culpa del cliente, 5xx = del servidor.
- **uvicorn** = el servidor que escucha en un puerto y pasa las peticiones a la `app`. `fastapi dev`
  (reload, 127.0.0.1) vs `fastapi run` (producción, 0.0.0.0).
- **Estructura `api/`**: `main.py` crea la app (`app = FastAPI()`) y engancha las rutas
  (`include_router`); `routes.py` define endpoints sobre un `router` y carga el modelo UNA vez al
  importarse (fail fast si falta el .pkl); `schemas.py` = contratos Pydantic. Solo `api/` sabe de FastAPI.
- **Pydantic** valida TIPOS, no sentido de negocio: `tenure_months=-5` es un int válido → 200 con
  predicción basura. Para restringir: `Field(ge=0)`. `HTTPValidationError`/`ValidationError` los
  añade FastAPI solo al documentar el 422 (`detail` con `loc`, `msg`, `type`).
- **/docs** se genera solo desde rutas + esquemas (OpenAPI) → la doc nunca se desactualiza.
- **curl** = cliente HTTP de terminal (`-X POST -H ... -d '{...}'`); `-sf` para usarlo en scripts/CI.
  Postman = cliente HTTP gráfico.
- **Batch vs real-time = dos formas de SERVIR el mismo modelo** (no de entrenar). Email de los lunes →
  batch (script programado); call center en vivo → API. SageMaker: Batch Transform vs Endpoints.
- **CI** = comprobaciones automáticas en cada push/PR en máquina limpia (lint, tests con datos
  pequeños, build + smoke test). **CD** solo en `main`. **Entrenar el modelo real es otro pipeline**
  (calendario / datos nuevos / drift); y otro deploy por promoción de modelo (deploy-on-promote).
  Código y modelo tienen ciclos de vida distintos.
- **Docker vs uv**: uv fija las librerías de Python; Docker fija TODO el entorno (SO, Python, archivos,
  puerto, comando) y lo hace portable. Se usan juntos (uv dentro de la imagen).
- **Dockerfile → (docker build) → imagen → (docker run) → contenedor**. Imagen = disco congelado
  (nombre con `-t`); contenedor = ordenador encendido con ese disco (nombre aleatorio o `--name`).
  `RUN`/`COPY` se ejecutan en el build; `CMD` en el run (solo vale el último; 1 contenedor = 1 proceso).
  `EXPOSE` solo documenta; el puente real es `-p host:contenedor`. `/app` existe solo dentro.
- **`.dockerignore`** = lista negra para `COPY .` (excluir `.venv`, `.env` con secretos, notebooks…).
  Alternativa más segura: lista blanca (`COPY src/ src/`…).
- **0.0.0.0 vs 127.0.0.1**: dentro del contenedor 127.0.0.1 = el propio contenedor → el servidor debe
  escuchar en 0.0.0.0 para aceptar lo que llega por el puente `-p`. Como cliente se usa 127.0.0.1.
- **Modelo en la imagen**: (b) copiar el .pkl local solo funciona en mi PC (no está en git); (a)
  entrenar en el build funciona en todas partes pero es de juguete; (c) lo bueno: descargar
  `@champion` del registry al arrancar (P3 / SageMaker: imagen + modelo en S3 por separado).
- **Docker Compose** = varios `docker run` con sus parámetros guardados en un YAML (en git), que además
  construye, ordena (`depends_on`) y conecta en red (por nombre). Para desarrollo local; en producción
  cada servicio en su sitio (BD en RDS). Volúmenes = carpeta del PC ↔ carpeta del contenedor.
- Comandos: `docker images`, `docker ps` (`-a` incluye parados), `docker logs`, `docker stop`,
  `docker rm`, `docker run -d --name X -p 8000:8000 img`, `docker run --rm img ls` (sustituye el CMD).
  `Exited (0)` = apagado limpio (Ctrl+C); `Exited (143)` = SIGTERM (stop).

### Sesión 2026-12-12 — cierre de la práctica de la Parte 2
- **Docker = cliente + daemon.** El comando `docker` solo envía órdenes; el daemon construye y ejecuta.
  Hablan por el socket `/var/run/docker.sock`. Cada motor tiene su propio almacén de imágenes.
- **curl vs Postman**: los dos son clientes HTTP; curl va en terminal y se puede automatizar (CI).
- **`docker build`** crea la imagen (base + copiar proyecto + instalar dependencias). El `CMD` queda
  anotado y solo se ejecuta al hacer `docker run`.
- **`compose.yaml`** guarda en git cómo se arranca el servicio. `docker run` es imperativo, Compose es
  declarativo. `docker compose config` valida; `up -d` levanta; `down` para y borra el contenedor.
- `up` NO reconstruye la imagen si ya existe → tras cambiar código: `docker compose up -d --build`.
- **`-d` (detached)**: el contenedor corre en segundo plano. Logs: `docker compose logs -f` (Ctrl+C ahí
  solo deja de mirar, no para el servidor).
- **`volumes: ./src:/app/src`** tapa el `src/` de la imagen con el de mi PC: solo para desarrollo.
- **`PYTHONUNBUFFERED=1`**: los logs salen al momento.

### Preguntas de cierre Parte 1 — lo que me faltó
- Notebook vs producción: añadir estado oculto, no testeable, diffs ilegibles en git.
- Reproducibilidad: además de librerías + datos + semilla → `uv.lock` (versiones exactas), la misma
  VERSIÓN del CSV, el mismo `config.yaml` y el mismo commit. Y registrar qué combinación produjo cada
  modelo → MLflow (Parte 3).

## Dudas pendientes / repasar
- [ ] **Deuda técnica (Parte 2, Dockerfile):** el modelo entra en la imagen COPIANDO el `.pkl` local
  (opción b). Solo funciona construyendo en mi PC: en un clon limpio / CI el `.pkl` no existe (está en
  `.gitignore`) → el build pasa pero el contenedor falla al arrancar (FileNotFoundError). Cambiar a
  (a) `RUN uv run scripts/train_model.py` antes de la Parte 4, o a (c) descargar `@champion` de MLflow
  (Parte 3 / así lo hace SageMaker: imagen con código + modelo aparte en S3).
- [x] Repasar el mapa del repo: el repo es una "estantería" con 5 proyectos independientes,
  cada uno con su `pyproject.toml`, `uv.lock`, `.venv` y datos.
- [x] Repasar el flujo `config.yaml → config.py → data.py / train.py`.
- [ ] Entender bien `uv run` frente a activar el entorno (`source .venv/bin/activate`).
- [ ] Ver en la Parte 3 cómo MLflow registra los params de cada entrenamiento (y los trials de Optuna).

## 🎯 Mi objetivo y plan (decidido 2026-12-11)
**Objetivo principal: saber usar MLflow y SageMaker.**
1. Parte 2 a buen ritmo (FastAPI + Docker, sin retos opcionales). Motivo: un endpoint de
   SageMaker ES un contenedor con una API (`GET /ping` = health, `POST /invocations` = predict).
2. Parte 3 (MLflow) A FONDO: experimentos propios, UI, registry, promover y hacer rollback.
3. Módulo extra SageMaker: (a) desplegar un modelo de MLflow en un endpoint (Serverless Inference),
   (b) MLflow gestionado en SageMaker como tracking server, (c) opcional: Training Job.
4. Partes 4 y 5 después o en paralelo.
- Equivalencias: train.py → Training Job · MLflow → MLflow gestionado · API+Docker → Endpoint ·
  /health → /ping · /predict → /invocations · Evidently → Model Monitor.
- ⚠️ Los endpoints en tiempo real y el MLflow gestionado cobran por hora aunque no se usen → borrar
  al terminar cada sesión.

## Plan AWS (tengo créditos de prueba)
- Orden: Parte 2 en local (uv → Docker) → **extra: despliegue MANUAL en AWS** (imagen en ECR →
  Lambda o ECS Fargate) → Parte 4: automatizarlo con GitHub Actions.
- Docker EMPAQUETA (imagen); AWS EJECUTA. No son alternativas.
- Antes de crear nada: alerta en AWS Budgets (5-10 $), usuario IAM (no root) + MFA, etiquetar
  recursos (`proyecto=mlops-curso`) y borrarlos al terminar. Los créditos caducan y se agotan.
- Access keys NUNCA en git → GitHub Secrets / OIDC en la Parte 4.
- Pendiente: ¿cuántos créditos tengo y cuándo caducan?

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
- `curl: (7) Failed to connect ... Connection refused` con el contenedor parado: había hecho Ctrl+C en
  la terminal del `docker run` → el contenedor se apaga. Solución: `docker run -d` o dos terminales.
- `Connection refused` con el contenedor `Up` y `0.0.0.0:8000->8000`: el docker de mi WSL es el de
  Windows (`/mnt/c/...`) y el puerto se publica en Windows, no en WSL. Diagnóstico: `docker logs`
  (la API estaba viva y respondía al navegador de Windows) + `which docker` + `curl` a la IP de
  Windows (`172.27.192.1:8000` → 200). Arreglado el 2026-12-12: motor WSL 2 + WSL Integration.
- `failed to connect to the docker API at unix:///var/run/docker.sock ... no such file`: estaba el
  cliente pero no el socket (integración a medias). Solución: apagar y encender Ubuntu en WSL Integration.
- `no configuration file provided: not found`: llamé al archivo `dockercompose.yaml`. Compose busca
  `compose.yaml` o `docker-compose.yaml`. El error dice que no encuentra el archivo, no que esté mal.
- `error: Failed to spawn: scripts/evaluate.py — No such file or directory`: lancé el comando desde la
  raíz del repo. Las rutas son relativas a la carpeta actual y `uv run` elige el `.venv` según el
  `pyproject.toml` más cercano → hacer `cd part-1-project-structure`. Truco: mirar el prompt antes.
