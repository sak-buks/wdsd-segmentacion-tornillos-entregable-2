#!/usr/bin/env bash
# Un solo comando para regenerar el análisis y el libro del E2 desde los resultados por corrida versionados.
# Uso: bash reproducir_e2.sh [carpeta_salida]   (por defecto /salida si existe, si no ./salida_reproduccion)
set -euo pipefail
OUT="${1:-$( [ -d /salida ] && echo /salida || echo salida_reproduccion )}"
mkdir -p "$OUT/analisis"
python analisis_e2.py results/e2/corridas results/e2/corridas.csv "$OUT/analisis"
python analisis_rq4.py results/e2/corridas "$OUT/analisis"
python - "$OUT/analisis" <<'PY'
import sys, glob, os
import pandas as pd
nuevo, peor = sys.argv[1], 0.0
for f in sorted(glob.glob("results/e2/analisis/*.csv")):
    g = os.path.join(nuevo, os.path.basename(f))
    if not os.path.exists(g):
        continue
    a, b = pd.read_csv(f), pd.read_csv(g)
    num = a.select_dtypes("number").columns
    d = float((a[num] - b[num]).abs().max().max()) if len(num) else 0.0
    peor = max(peor, d)
    print(f"{os.path.basename(f)}: discrepancia máxima {d:.2e}")
print(f"DISCREPANCIA MÁXIMA GLOBAL: {peor:.2e}")
PY
python plantillas_e2.py > /dev/null
jupyter-book build . --path-output "$OUT" > "$OUT/build.log" 2>&1 && echo "Libro en $OUT/_build/html/index.html" \
  || echo "El libro no se construyó: ver $OUT/build.log"
