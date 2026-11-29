# Entorno reproducible del análisis y del libro del E2 (no entrena: el entrenamiento necesita GPU y los tres entornos
# congelados requirements_wdsd_*_congelado.txt, ver ENTRENAMIENTO_E2.md).
#   docker build -t wdsd-e2 .
#   docker run --rm -v "$PWD/salida:/salida" wdsd-e2
# Regenera la tabla principal, RQ1, RQ2, RQ4 y las tablas A.2/A.3, las compara con las versionadas y construye el libro.
FROM python:3.13.1-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /e2
COPY requirements_analisis.txt .
RUN pip install -r requirements_analisis.txt
COPY . .
CMD ["bash", "reproducir_e2.sh"]
