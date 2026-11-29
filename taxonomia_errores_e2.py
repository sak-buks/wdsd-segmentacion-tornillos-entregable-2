"""Taxonomía de errores de los tres mejores modelos (enunciado E2 §12.3), por reglas fijadas antes de contar.

Uso: python taxonomia_errores_e2.py results/e2/corridas results/e2/corridas.csv datos_inst/coco results/e2/taxonomia

Mismo emparejamiento que la métrica primaria: predicciones sobre el umbral de val de cada corrida,
húngaro por IoU de máscara, acierto si IoU >= 0,5. Cada error recibe una sola categoría:

Falsos negativos (tornillo anotado sin predicción emparejada):
  FN-localización   alguna predicción sobre el umbral lo cubre con 0,1 <= IoU < 0,5
  FN-confianza      ninguna sobre el umbral lo cubre, pero una bajo el umbral tiene IoU >= 0,5
  FN-omitido        ninguna predicción guardada lo cubre con IoU >= 0,1 (o solo bajo el umbral con IoU < 0,5)
Falsos positivos (predicción sobre el umbral sin emparejar):
  FP-duplicado      IoU >= 0,5 con un tornillo que ya emparejó otra predicción
  FP-localización   0,1 <= IoU < 0,5 con algún tornillo
  FP-fondo          IoU < 0,1 con todos los tornillos (incluye tornillos reales sin anotar)

El IC 95 % de cada proporción es bootstrap por grupo de escena (2000 remuestreos), con las 5 semillas juntas.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools import mask as mu
from scipy.optimize import linear_sum_assignment

RUNS, CSV, COCO_DIR, OUT = (Path(x) for x in sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True)
MODELOS = ["maskrcnn", "htc", "cascade"]  # los tres mejores por F1 en test (capítulo 4)
SEEDS = range(42, 47)
TERCILES = ["pequeño", "mediano", "grande"]
rng = np.random.default_rng(0)

test = json.loads((COCO_DIR / "test.json").read_text(encoding="utf8"))
val = json.loads((COCO_DIR / "val.json").read_text(encoding="utf8"))
cortes = np.percentile([a["area"] for a in val["annotations"]], [100 / 3, 200 / 3])
imgs = {i["id"]: i for i in test["images"]}
gts = defaultdict(list)
for a in test["annotations"]:
    i = imgs[a["image_id"]]
    r = mu.frPyObjects(a["segmentation"], i["height"], i["width"])
    gts[a["image_id"]].append(mu.merge(r) if isinstance(r, list) else r)
corr = pd.read_csv(CSV)
umbral = {(r.modelo, int(r.semilla)): float(r.umbral_score) for r in corr.itertuples()}


def tercil(area):
    return TERCILES[int(np.searchsorted(cortes, area, side="right"))]


filas = []
for m in MODELOS:
    for s in SEEDS:
        preds = json.loads((RUNS / f"{m}_s{s}" / "preds_test.json").read_text())
        por_img = defaultdict(list)
        for p in preds:
            por_img[int(p["image_id"])].append(p)
        u = umbral[(m, s)]
        for iid, info in imgs.items():
            g = gts.get(iid, [])
            sobre = [p["segmentation"] for p in por_img[iid] if p["score"] >= u]
            bajo = [p["segmentation"] for p in por_img[iid] if p["score"] < u]
            iou = mu.iou(sobre, g, [0] * len(g)) if (sobre and g) else np.zeros((len(sobre), len(g)))
            iou = np.asarray(iou).reshape(len(sobre), len(g))
            emp_d, emp_g = set(), set()
            if sobre and g:
                f, c = linear_sum_assignment(-iou)
                for a, b in zip(f, c):
                    if iou[a, b] >= 0.5:
                        emp_d.add(a); emp_g.add(b)
            iou_bajo = mu.iou(bajo, g, [0] * len(g)) if (bajo and g) else np.zeros((len(bajo), len(g)))
            iou_bajo = np.asarray(iou_bajo).reshape(len(bajo), len(g))
            base = dict(modelo=m, semilla=s, imagen=iid, grupo=info["grupo"])
            for j, r in enumerate(g):
                if j in emp_g:
                    continue
                mx = iou[:, j].max() if sobre else 0.0
                mxb = iou_bajo[:, j].max() if bajo else 0.0
                cat = "FN-localización" if mx >= 0.1 else ("FN-confianza" if mxb >= 0.5 else "FN-omitido")
                filas.append({**base, "tipo": "FN", "categoria": cat, "tercil": tercil(float(mu.area(r)))})
            for k, r in enumerate(sobre):
                if k in emp_d:
                    continue
                fila = iou[k] if g else np.zeros(0)
                if g and any(fila[j] >= 0.5 for j in emp_g):
                    cat = "FP-duplicado"
                elif g and fila.max() >= 0.1:
                    cat = "FP-localización"
                else:
                    cat = "FP-fondo"
                filas.append({**base, "tipo": "FP", "categoria": cat, "tercil": tercil(float(mu.area(r)))})
    print("listo", m, flush=True)

err = pd.DataFrame(filas)
err.to_csv(OUT / "errores_por_caso.csv", index=False)

grupos = sorted(err.grupo.unique())
res = []
for (m, tipo), d in err.groupby(["modelo", "tipo"]):
    cats = sorted(d.categoria.unique())
    cnt = d.groupby(["grupo", "categoria"]).size().unstack(fill_value=0).reindex(grupos, fill_value=0)
    boot = []
    for _ in range(2000):
        idx = rng.choice(len(grupos), len(grupos), replace=True)
        t = cnt.iloc[idx].sum()
        boot.append((t / t.sum()).reindex(cats).values if t.sum() else np.full(len(cats), np.nan))
    boot = np.array(boot)
    tot = cnt.sum()
    for i, c in enumerate(cats):
        res.append(dict(modelo=m, tipo=tipo, categoria=c, n=int(tot.get(c, 0)), total_tipo=int(tot.sum()),
                        proporcion=tot.get(c, 0) / tot.sum(),
                        ic_lo=np.nanpercentile(boot[:, i], 2.5), ic_hi=np.nanpercentile(boot[:, i], 97.5)))
tab = pd.DataFrame(res)
tab.to_csv(OUT / "taxonomia_resumen.csv", index=False)
por_tercil = err.groupby(["modelo", "tipo", "categoria", "tercil"]).size().unstack(fill_value=0)
por_tercil.to_csv(OUT / "taxonomia_por_tercil.csv")
print(tab.round(3).to_string(index=False))
print(por_tercil.to_string())
