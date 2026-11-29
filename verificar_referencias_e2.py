"""Verifica los DOI de literatura/e2/referencias_e2.csv y de los 64 estudios de la hoja de extracción, y genera literatura/e2/referencias_e2.bib.

Para cada DOI pide a doi.org el BibTeX (negociación de contenido) y comprueba que el título contenga las palabras
esperadas. Las referencias sin DOI (software, NeurIPS, ICML, BMVC, arXiv) se escriben a mano al final del .bib.
Necesita internet. Uso:  python verificar_referencias_e2.py
Salida: literatura/e2/referencias_e2.bib y literatura/e2/verificacion_doi_e2.csv (ok / falla por referencia).
"""
import csv
import re
import time
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
ENT = RAIZ / "literatura" / "e2" / "referencias_e2.csv"
BIB = RAIZ / "literatura" / "e2" / "referencias_e2.bib"
VER = RAIZ / "literatura" / "e2" / "verificacion_doi_e2.csv"

SIN_DOI = r"""
@inproceedings{wang2020solov2, title={{SOLOv2}: Dynamic and Fast Instance Segmentation}, author={Wang, Xinlong and Zhang, Rufeng and Kong, Tao and Li, Lei and Shen, Chunhua}, booktitle={Advances in Neural Information Processing Systems}, volume={33}, pages={17721--17732}, year={2020}}
@inproceedings{guo2017calibration, title={On Calibration of Modern Neural Networks}, author={Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q.}, booktitle={Proceedings of the 34th International Conference on Machine Learning}, pages={1321--1330}, year={2017}}
@incollection{platt1999, title={Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods}, author={Platt, John}, booktitle={Advances in Large Margin Classifiers}, publisher={MIT Press}, pages={61--74}, year={1999}}
@inproceedings{petsiuk2018rise, title={{RISE}: Randomized Input Sampling for Explanation of Black-box Models}, author={Petsiuk, Vitali and Das, Abir and Saenko, Kate}, booktitle={British Machine Vision Conference (BMVC)}, year={2018}}
@article{demsar2006, title={Statistical Comparisons of Classifiers over Multiple Data Sets}, author={Dem{\v{s}}ar, Janez}, journal={Journal of Machine Learning Research}, volume={7}, pages={1--30}, year={2006}}
@misc{chen2019mmdetection, title={{MMDetection}: Open {MMLab} Detection Toolbox and Benchmark}, author={Chen, Kai and others}, year={2019}, eprint={1906.07155}, archivePrefix={arXiv}}
@software{jocher2023yolov8, title={Ultralytics {YOLOv8}}, author={Jocher, Glenn and Chaurasia, Ayush and Qiu, Jing}, year={2023}, version={8.0.0}, url={https://github.com/ultralytics/ultralytics}}
@software{jocher2024yolo11, title={Ultralytics {YOLO11}}, author={Jocher, Glenn and Qiu, Jing}, year={2024}, version={11.0.0}, url={https://github.com/ultralytics/ultralytics}}
@software{ultralytics2026yolo26, title={Ultralytics {YOLO26}}, author={{Ultralytics}}, year={2026}, url={https://github.com/ultralytics/ultralytics}}
"""


def bibtex(doi):
    req = urllib.request.Request(f"https://doi.org/{doi}", headers={"Accept": "application/x-bibtex; charset=utf-8",
                                                                     "User-Agent": "verificar-referencias/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf8")


def main():
    filas, bib = [], []
    refs = list(csv.DictReader(ENT.open(encoding="utf8")))
    hoja = RAIZ / "literatura" / "e2" / "hoja_extraccion_E2.csv"
    for h in csv.DictReader(hoja.open(encoding="utf8")):  # los 64 estudios incluidos, clave = id del cribado
        if h["doi"]:
            palabra = max(re.findall(r"[A-Za-z]{4,}", h["title"]) or [""], key=len)
            refs.append({"clave": h["id"], "doi": h["doi"], "palabras_titulo": palabra, "nota": "estudio incluido"})
    for x in refs:
        if not x["doi"]:
            filas.append({**x, "estado": "sin DOI (entrada manual)", "titulo_doi": ""})
            continue
        try:
            b = bibtex(x["doi"])
            t = re.search(r"title\s*=\s*\{(.+?)\},", b, re.S)
            titulo = t.group(1) if t else ""
            ok = x["palabras_titulo"].lower() in titulo.lower().replace("{", "").replace("}", "")
            b = re.sub(r"^@(\w+)\{[^,]+,", lambda m: f"@{m.group(1)}{{{x['clave']},", b.strip(), count=1)
            bib.append(b)
            filas.append({**x, "estado": "ok" if ok else "REVISAR: el título no coincide", "titulo_doi": titulo})
        except Exception as e:  # noqa: BLE001
            filas.append({**x, "estado": f"FALLA: {e}", "titulo_doi": ""})
        print(x["clave"], "->", filas[-1]["estado"], "|", filas[-1]["titulo_doi"][:70])
        time.sleep(0.5)
    BIB.write_text("\n\n".join(bib) + "\n" + SIN_DOI, encoding="utf8")
    with VER.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
    print(f"\n{sum(f['estado'] == 'ok' for f in filas)} ok de {sum(bool(f['doi']) for f in filas)} con DOI. Escrito {BIB.name}.")


if __name__ == "__main__":
    main()
