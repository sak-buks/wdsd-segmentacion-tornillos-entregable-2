"""Tablas A.2 (principal) y A.3 (contrastes confirmatorios) del enunciado, armadas desde los resultados ya guardados.

No entrena ni predice. Uso:  python plantillas_e2.py   ->  results/e2/plantillas/tabla_A2.csv, tabla_A3.csv y .md
IC del F1 por modelo: bootstrap de los 14 grupos de test (2000 remuestreos, semilla 0) sobre el F1 por grupo promediado
en las 5 semillas, igual que en el resto del análisis.
"""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / "results" / "e2"
SAL = R / "plantillas"
NOMBRE = {"maskrcnn": "Mask R-CNN", "yolov8": "YOLOv8-seg", "solov2": "SOLOv2", "clasico": "Regresión logística por píxel",
          "vacio": "Máscara vacía", "mask2former": "Mask2Former", "yolov7": "YOLOv7-seg", "yolov9": "YOLOv9-seg",
          "yolo26": "YOLO26-seg", "yolo11": "YOLO11-seg", "cascade": "Cascade Mask R-CNN", "htc": "HTC",
          "pointrend": "PointRend", "msrcnn": "MS R-CNN", "condinst": "CondInst"}
TIPO = {"vacio": "Baseline trivial", "clasico": "Baseline clásico", "maskrcnn": "Base E1", "yolov8": "Base E1",
        "solov2": "Base E1"}
DECISION = {"equivalente": "Equivalente", "no concluyente": "No concluyente",
            "significativa y relevante": "Significativa y relevante",
            "significativa sin relevancia": "Significativa sin relevancia"}


def f(x, d=3):
    return "—" if pd.isna(x) else f"{x:.{d}f}".replace(".", ",")


def main():
    g = pd.read_csv(R / "analisis" / "f1_grupo_por_semilla.csv")
    por_sem = g.groupby(["modelo", "semilla"]).f1_grupo.mean().unstack()
    pm = g.groupby(["modelo", "grupo"]).f1_grupo.mean().unstack()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, pm.shape[1], (2000, pm.shape[1]))
    ic = {m: np.percentile(pm.loc[m].values[idx].mean(1), [2.5, 97.5]) for m in pm.index}
    cal = pd.read_csv(R / "analisis_extra2" / "calibracion_completa.csv").set_index("modelo")
    rob = pd.read_csv(R / "analisis_extra2" / "indice_robustez.csv").set_index("modelo")
    lat = pd.read_csv(R / "analisis_extra" / "latencia_tabla.csv").set_index("modelo")
    rango = pd.read_csv(R / "analisis" / "friedman_rangos.csv").set_index("modelo").rango_medio
    orden = ["vacio", "clasico", "maskrcnn", "yolov8", "solov2"] + \
        [m for m in por_sem.mean(axis=1).sort_values(ascending=False).index if m not in ("clasico", "maskrcnn", "yolov8", "solov2")]
    filas = []
    for m in orden:
        if m == "vacio":
            media, de, lo, hi = 0.0, 0.0, 0.0, 0.0
        else:
            v = por_sem.loc[m].dropna(); media, de = v.mean(), v.std(ddof=1); lo, hi = ic[m]
        lt = lat.loc[m] if m in lat.index else None
        costo = "—" if lt is None else (f"{lt.parametros / 1e6:.1f} M; {lt.gflops_una_imagen:.0f} GFLOPs; "
                                        f"{lt.media_ms:.0f} ms" + (" ‡" if pd.isna(lt.mediana_ms) else "")).replace(".", ",")
        filas.append({"Tipo": TIPO.get(m, "Top 10"), "Modelo": NOMBRE[m],
                      "F1 por grupo (media ± DE)": f"{f(media)} ± {f(de)}", "IC 95 %": f"[{f(lo)}, {f(hi)}]",
                      "ECE": f(cal.ECE.get(m, np.nan)),
                      "Robustez (ruido / desenfoque)": "—" if m not in rob.index else
                      f"{f(rob.loc[m].mean_ruido, 2)} / {f(rob.loc[m].mean_desenfoque, 2)}",
                      "Costo (parámetros; GFLOPs; latencia)": costo, "Rango promedio": f(rango.get(m, np.nan), 2)})
    a2 = pd.DataFrame(filas)
    c = pd.read_csv(R / "analisis" / "rq1_top10_vs_baseline.csv")
    ef = pd.read_csv(R / "analisis_extra" / "rq1_tamanos_efecto.csv").set_index("modelo")
    c = c.sort_values("p_holm").sort_values("dif_media", ascending=False)
    a3 = pd.DataFrame([{
        "Contraste": f"{NOMBRE[x.modelo]} − Mask R-CNN",
        "Prueba y supuestos": f"Wilcoxon pareado unilateral, 14 grupos (Shapiro p = {f(x.shapiro_p)}; t pareado como sensibilidad, p = {f(x.p_t_sensib)})",
        "Diferencia e IC 95 %": f"{f(x.dif_media)} [{f(x.ic95_lo)}, {f(x.ic95_hi)}]",
        "Tamaño de efecto": f"d pareada {f(ef.loc[x.modelo].d_cohen_pareada, 2)}; r biserial {f(ef.loc[x.modelo].r_biserial, 2)}",
        "p sin ajustar": f(x.p_wilcoxon, 4), "p Holm": f(x.p_holm, 4),
        "Decisión frente a δ = 0,20": DECISION.get(x.decision, x.decision)} for x in c.itertuples()])
    SAL.mkdir(parents=True, exist_ok=True)
    a2.to_csv(SAL / "tabla_A2.csv", index=False); a3.to_csv(SAL / "tabla_A3.csv", index=False)
    md = lambda d: "\n".join(["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)] +  # noqa: E731
                             ["| " + " | ".join(map(str, r)) + " |" for r in d.values])
    (SAL / "tabla_A2.md").write_text(md(a2), encoding="utf8"); (SAL / "tabla_A3.md").write_text(md(a3), encoding="utf8")
    print(md(a2)); print(); print(md(a3))


if __name__ == "__main__":
    main()
