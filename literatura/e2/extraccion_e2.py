"""Hoja de extracción y valoración de calidad de los 64 estudios incluidos en la capa A (enunciado E2 §3.1).

Uso: python literatura/e2/extraccion_e2.py   (requiere pandas)
Entrada: literatura/e2/registros_unicos_E2.csv (salida de cribado_e2.py).
Salida:  literatura/e2/extraccion_E2.csv y literatura/e2/extraccion_resumen_E2.json.

Los campos se extraen de título y resumen con las reglas de abajo, fijadas antes de contar. No se leyó el texto
completo: un campo marcado 0 significa "no se declara en el resumen", no "no existe en el paper".
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).parent
REG = {
    # dataset público con nombre conocido; si no, se busca la mención de un dataset propio
    "dataset_publico": r"\b(COCO|Cityscapes|iSAID|NWPU|DOTA|LVIS|ADE20K|Pascal|VOC|KITTI|AI-TOD|VisDrone|BDD100K|"
                       r"WDSD|DSB|MoNuSeg|BBBC|SODA|xView|TinyPerson|HRSID|SSDD)\b",
    "dataset_propio": r"(self[- ]?(built|made|constructed|collected)|our (own )?dataset|we (construct|build|collect|create)"
                      r"|new dataset|proposed dataset|custom dataset|collected (a|an|the) dataset|constructed (a|an) dataset)",
    "metricas": r"\b(mAP|AP50|AP\b|average precision|mIoU|IoU|F1|Dice|PQ|panoptic quality|recall|precision)",
    "particion": r"(cross[- ]validation|k-fold|\bfold|train(ing)?[ /-]+(val|test)|split|hold[- ]out|test set)",
    "repeticiones": r"(\bseeds?\b|repeated (runs|experiments|trials)|independent runs|\bruns\b.*(mean|average)|"
                    r"mean (±|\+/-) ?(std|sd)|standard deviation)",
    "prueba_estadistica": r"(p[- ]?value|p ?< ?0\.|statistically significant|significance test|t-test|wilcoxon|"
                          r"friedman|anova|mcnemar|bootstrap|confidence interval)",
    "codigo_publico": r"(github|gitee|code (is|will be|are) (publicly )?(available|released)|publicly available code|"
                      r"open[- ]source (code|implementation))",
    "objetos_pequenos": r"(small|tiny|minute|miniature|micro)[- ](object|target|instance|defect|part)",
}


def marca(texto: str, patron: str) -> int:
    return int(bool(re.search(patron, texto, flags=re.IGNORECASE)))


d = pd.read_csv(AQUI / "registros_unicos_E2.csv")
inc = d[(d.decision_final == "incluir") & d.cadenas.str.contains("A")].copy()
txt = (inc.title.fillna("") + ". " + inc.abstract.fillna(""))
for campo, patron in REG.items():
    inc[campo] = txt.map(lambda t, p=patron: marca(t, p))
inc["n_arquitecturas"] = inc.n_arq_instancias
# Revisión humana de las marcas de repeticiones y prueba (las que sostienen el gap); se leyó el resumen completo.
# prueba_entre_modelos: la prueba compara arquitecturas entre sí, no subgrupos de datos.
inc["prueba_entre_modelos"] = inc.prueba_estadistica
REVISION = {
    "R0024": dict(repeticiones=0, nota_revision="'seed selection' en val: elige una semilla, no repite corridas; IC bootstrap por imagen entre modelos"),
    "R0019": dict(prueba_entre_modelos=0, nota_revision="Mann-Whitney entre subgrupos de pacientes (con y sin implante), no entre modelos"),
}
inc["nota_revision"] = ""
for rid, cambios in REVISION.items():
    for campo, valor in cambios.items():
        inc.loc[inc.id == rid, campo] = valor
# Valoración de calidad (enunciado §3.1): tres riesgos, de 0 (bajo) a 1 (alto o no declarado)
inc["riesgo_fuga"] = 1 - inc.particion          # partición no descrita en el resumen
inc["riesgo_repeticiones"] = 1 - inc.repeticiones  # una sola corrida o no declarado
inc["riesgo_inferencia"] = 1 - inc.prueba_entre_modelos
inc["riesgo_total"] = inc[["riesgo_fuga", "riesgo_repeticiones", "riesgo_inferencia"]].sum(axis=1)
cols = ["id", "year", "src", "doi", "title", "arquitecturas_mencionadas", "n_arquitecturas", "dataset_publico",
        "dataset_propio", "objetos_pequenos", "metricas", "particion", "repeticiones", "prueba_estadistica",
        "prueba_entre_modelos", "codigo_publico", "riesgo_fuga", "riesgo_repeticiones", "riesgo_inferencia", "riesgo_total", "nota_revision"]
inc[cols].sort_values(["year", "id"], ascending=[False, True]).to_csv(AQUI / "extraccion_E2.csv", index=False)

n = len(inc)
res = {c: {"n": int(inc[c].sum()), "porcentaje": round(100 * inc[c].mean(), 1)}
       for c in ["dataset_publico", "dataset_propio", "objetos_pequenos", "metricas", "particion", "repeticiones",
                 "prueba_estadistica", "prueba_entre_modelos", "codigo_publico"]}
res["n_estudios"] = n
res["mediana_arquitecturas"] = float(inc.n_arquitecturas.median())
res["riesgo_total_distribucion"] = {int(k): int(v) for k, v in inc.riesgo_total.value_counts().sort_index().items()}
res["repeticiones_y_prueba"] = int(((inc.repeticiones == 1) & (inc.prueba_estadistica == 1)).sum())
res["objetos_pequenos_con_prueba"] = int(((inc.objetos_pequenos == 1) & (inc.prueba_entre_modelos == 1)).sum())
res["ids_con_prueba_estadistica"] = inc.loc[inc.prueba_estadistica == 1, "id"].tolist()
res["ids_con_repeticiones"] = inc.loc[inc.repeticiones == 1, "id"].tolist()
(AQUI / "extraccion_resumen_E2.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf8")
print(json.dumps(res, indent=1, ensure_ascii=False))
