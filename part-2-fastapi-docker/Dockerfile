# Empaqueta la API de churn en una imagen Docker.
#
#   Construir:  docker build -t churn-api .
#   Ejecutar:   docker run -p 8000:8000 churn-api

# 1. Imagen base: Python 3.12 en su versión ligera ("slim")
FROM python:3.12-slim

# 2. Traer uv a la imagen (se copia el binario desde la imagen oficial de uv).
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/ 

# 3. Carpeta de trabajo dentro del contenedor.
WORKDIR /app
# 4. Copiar el proyecto (todo lo que .dockerignore no excluya).
COPY . /app
# 5. Instalar las dependencias EXACTAS del uv.lock, sin el grupo dev.
RUN uv sync --frozen --no-cache --no-dev
# 6. Que haya un modelo que servir (decisión tuya: mira las opciones en el chat).
# El modelo (models/churn_model.pkl) entra con el COPY del paso 4. Requiere haberlo entrenado antes en local.
# 7. Documentar el puerto en el que escucha la API.
EXPOSE 8000
# 8. Comando de arranque del servidor. Debe escuchar en 0.0.0.0, no en 127.0.0.1.
CMD ["uv", "run", "fastapi", "run", "src/my_ml_project/api/main.py", "--port", "8000"]