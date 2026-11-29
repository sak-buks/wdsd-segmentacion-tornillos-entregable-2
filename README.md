# WDSD: benchmark de 10 modelos de segmentación de instancias de tornillos, entregable 2 de Deep Learning

**Autores:** Ivan Berrio, Jose David Castillo y Jaime Besada.

Segmentación de instancias de tornillos en el WEEE Disassembly Screw Dataset (WDSD): cada tornillo es un objeto que hay que encontrar y delimitar. El entregable 2 compara un Top 10 de modelos de la literatura contra los tres modelos base del [entregable 1](https://github.com/BESADAJ/wdsd-segmentacion-tornillos-entregable-1), un baseline no profundo y uno trivial, con preregistro, 5 semillas por modelo y pruebas estadísticas por grupo de escena. **Versión de entrega (2026-11-28).** Todas las secciones del enunciado tienen su capítulo. Lo poco que no se pudo hacer está en [Pendientes](#pendientes).

**[Libro en línea](https://sak-buks.github.io/wdsd-segmentacion-tornillos-entregable-2/)** (Jupyter Book, publicado por GitHub Actions en cada push a `main`).

**Empieza por [`index.md`](index.md)** (portada del libro) **y por [`notebooks/resultados_e2.ipynb`](notebooks/resultados_e2.ipynb).** Es el notebook de resultados, ya ejecutado, así que se puede leer sin descargar los datos:

1. Control de calidad del cálculo.
2. Tabla principal: F1 por grupo en test, parámetros y tiempo por corrida.
3. RQ1: Top 10 contra el mejor baseline (Wilcoxon, Holm, IC bootstrap).
4. RQ2: familia de dos etapas frente a prototipos.
5. Comparación global (Friedman, Nemenyi) y pares exploratorios.
6. Estabilidad entre semillas y mejor época.
7. RQ4 (sobreajuste), curvas por época y subentrenamiento.

El mismo informe se publica como **Jupyter Book** (`_config.yml` y `_toc.yml` en la raíz). Capítulos:

- [`informe/literatura.md`](informe/literatura.md): revisión de literatura con PRISMA 2020 y selección del Top 10.
- [`informe/extraccion.md`](informe/extraccion.md): hoja de extracción y valoración de calidad de los 64 estudios.
- [`informe/modelos_top10.md`](informe/modelos_top10.md): ficha por modelo, preentrenamiento, matriz comparativa y gap.
- [`preregistro_E2.md`](preregistro_E2.md): lo que se fijó antes de entrenar.
- [`ENTRENAMIENTO_E2.md`](ENTRENAMIENTO_E2.md) y [`results/e2/prueba_humo/README.md`](results/e2/prueba_humo/README.md): protocolo común, prueba de humo y desviaciones declaradas.
- [`notebooks/registro_e2.ipynb`](notebooks/registro_e2.ipynb): búsqueda de hiperparámetros, configuración elegida por modelo, regla de selección verificada y entornos registrados de las 70 corridas.
- [`informe/exploratorios.md`](informe/exploratorios.md): RQ3 por tamaño, calibración, robustez, latencia, costo, tamaños de efecto, varianza, Pareto, errores compartidos, incertidumbre y presupuesto de épocas.
- [`informe/interpretabilidad.md`](informe/interpretabilidad.md): mapas de oclusión de los tres mejores.
- [`informe/ablacion_sanidad.md`](informe/ablacion_sanidad.md) e [`informe/auditoria_paper_guia.md`](informe/auditoria_paper_guia.md): ablación, sanidad, auditoría de fuga y paper guía.
- [`informe/techo_errores.md`](informe/techo_errores.md): techo de desempeño (γ) y taxonomía de errores.
- [`informe/conclusiones.md`](informe/conclusiones.md): conclusiones.
- [`informe/reproducibilidad.md`](informe/reproducibilidad.md): qué se regenera sin GPU, entornos y qué deja cada corrida.
- [`informe/pendientes.md`](informe/pendientes.md): alcance y pendientes.

Para construirlo:

```bash
pip install -r requirements_analisis.txt
jupyter-book build .
```

El libro queda en `_build/html/index.html`. Usa las salidas guardadas en los notebooks, así que no hace falta el dataset ni una GPU.

## Estado del entregable

| Sección del enunciado | Peso | Estado |
|---|---|---|
| Problema, hipótesis, preregistro y EDA | 15 % | Hecho: preregistro fechado, trazabilidad del EDA (tabla A.1), auditoría de fuga y potencia |
| Revisión de literatura, paper guía y gap | 15 % | Hecho: PRISMA, Top 10, hoja de extracción, ficha por modelo, matriz comparativa, gap, y paper guía con réplica y limitación |
| Implementación de los modelos y rigor experimental | 25 % | Hecho: búsqueda de hiperparámetros y 70 corridas finales (`results/e2/`); la búsqueda de arquitectura (§14) no aplica |
| Benchmark e inferencia estadística | 20 % | Hecho: RQ1 y RQ2, Friedman con Nemenyi, tamaños de efecto y modelo mixto |
| Ruta por tipo de problema (ajuste, sobreajuste, calibración, robustez, incertidumbre, interpretabilidad) | 15 % | Hecho: RQ4, calibración, robustez, incertidumbre, interpretabilidad, techo (γ) y taxonomía de errores |
| Reproducibilidad, redacción y defensa | 10 % | Hecho: entornos congelados, prueba de entorno limpio y checklist del Apéndice B; la defensa es oral |

**Resultados (test, F1 de instancia por grupo, media de 5 semillas):**
- Mask R-CNN (base del E1, mejor baseline por validación): 0,726.
- HTC: 0,724. Cascade Mask R-CNN: 0,723. MS R-CNN: 0,716. PointRend: 0,701.
- YOLOv7-seg: 0,638. CondInst: 0,607. YOLO26: 0,569. YOLOv8 (base): 0,566. Mask2Former: 0,545. YOLO11: 0,530. YOLOv9: 0,405. SOLOv2 (base): 0,231.

Ningún modelo del Top 10 supera a Mask R-CNN (RQ1, Holm p = 1 en los 10 contrastes). La familia de dos etapas supera a la de prototipos por +0,181 de F1, en 13 de 14 grupos (RQ2, Wilcoxon p = 0,00024); la comparación mezcla familia, marco de software y presupuesto, así que no identifica la causa. Una de las cinco semillas de Mask2Former colapsó (F1 0,30 frente a 0,53–0,66).

## Modelos

- [`ENTRENAMIENTO_E2.md`](ENTRENAMIENTO_E2.md) tiene el protocolo, los comandos y los entornos.
- `entrenar_e2.py` es el orquestador (solo biblioteca estándar): lanza cada corrida en el entorno de su marco (`wdsd_dl`, `wdsd_mmdet` o `wdsd_yolo9`, con los `requirements_wdsd_*_congelado.txt`). `src/wdsd_e2/` tiene un trabajador por marco.
- Top 10: Mask2Former, YOLOv7-seg, YOLOv9-seg, YOLO26n-seg, YOLO11n-seg, Cascade Mask R-CNN, HTC, PointRend, Mask Scoring R-CNN y CondInst. Modelos base del E1 reentrenados con el mismo presupuesto: Mask R-CNN, YOLOv8n-seg y SOLOv2. Baselines: regresión logística por píxel y máscara vacía.
- `analisis_e2.py` hace el análisis del preregistro §5: Wilcoxon con Holm, bootstrap por grupos, Friedman con Nemenyi y pares con Benjamini–Hochberg. `analisis_rq4.py` calcula la brecha entre entrenamiento y validación (RQ4) y las curvas por época.
- Cada corrida deja en `results/e2/corridas/<modelo>_s<semilla>/` sus métricas, el F1 por imagen y las predicciones. Los pesos no se versionan.
- Todas las corridas finales se hicieron en una RTX 3060 Laptop de 6 GB.

## Lo que debes saber antes de reproducir

1. **Mismo presupuesto para todos:** 6 épocas, lote efectivo 2 (372 pasos por época), calentamiento y coseno, AMP, solo volteo horizontal y pesos de COCO. La tasa de aprendizaje se eligió por modelo entre 3 valores (por defecto × 0,5, 1 y 2) con la semilla 42.
2. **Métrica primaria:** F1 de instancia por imagen con IoU de máscara ≥ 0,5, promediado por grupo de escena. La unidad de independencia es el grupo; test tiene 14. δ = 0,20, heredado del E1 (allí se fijó después de ver resultados; se declara).
3. **La partición es la agrupada del E1** (744 / 93 / 108 imágenes). No uses la partición oficial como principal: tiene fuga por escena.
4. **No reduzcas la imagen.** El diámetro mediano de un tornillo es 10,6 px; los modelos con RPN usan anclas de 8 a 128 px.
5. **Cinco modelos corren en MMDetection y no en el código de sus autores:** Cascade, MS R-CNN, PointRend, Mask2Former y CondInst. YOLOv7 y YOLOv9 usan los repos oficiales con parches declarados en `results/e2/prueba_humo/repos_oficiales/README.md`.
6. **Ninguna corrida se excluyó.** Mask2Former tiene una semilla inestable que se reporta; el preregistro solo permite excluir por fallo técnico.

## Pendientes

- [x] Preregistro, prueba de humo y piloto de tiempo.
- [x] Revisión de literatura, Top 10, hoja de extracción (`literatura/e2/extraccion_e2.py`), ficha por modelo, matriz comparativa y gap (capítulos 2.1 y 2.2).
- [x] Búsqueda de hiperparámetros y 70 corridas finales.
- [x] Análisis estadístico de RQ1, RQ2 y RQ4, y curvas por época.
- [x] RQ3, calibración, robustez y latencia de los 13 modelos, costo, tamaños de efecto, varianza, Pareto, errores compartidos e incertidumbre.
- [x] Ablación, sanidad, auditoría de fuga, paper guía, interpretabilidad y análisis cualitativo.
- [x] Techo de desempeño (γ = 0,27) y taxonomía de errores de los tres mejores (`taxonomia_errores_e2.py`, capítulo 5.6).
- [x] Resumen estructurado, amenazas a la validez, checklist del Apéndice B y prueba de entorno limpio.
- [ ] Re-anotación independiente (techo no optimista) y revisión manual de una muestra de errores: sin segundo anotador; se declara.
- [ ] Dockerfile (opcional en el E2).

## Preregistro

El preregistro se publicó antes del primer entrenamiento en el repositorio del entregable 1 (rama `e2-revision-prueba-humo`, release `e2-preregistro`): <https://github.com/BESADAJ/wdsd-segmentacion-tornillos-entregable-1/tree/e2-revision-prueba-humo>. [`preregistro_E2.md`](preregistro_E2.md) es el mismo documento; este repositorio es posterior a las corridas. El archivo es idéntico en el tag y aquí (hash de git `e688df6f9852f7622ef3f88dd632ed1ac3d73048`); GitHub fecha el tag el 17-nov-2026 a las 00:10 (hora de Colombia) y la primera corrida de la búsqueda de hiperparámetros es de las 00:24. Detalle y límites en [`index.md`](index.md).

## Datos

El dataset no está en este repositorio porque pesa 2,7 GB y no tiene licencia declarada. Descarga la carpeta `WDSD` desde la [página oficial](https://vcl.iti.gr/dataset/weee-disassembly-screw-dataset/) (dos archivos zip; hacen falta los dos) y extráelos junto a este repositorio. Debes tener 945 pares y 4.398 instancias COCO. `entrenar_e2.py datos` genera `datos_inst/` (COCO y YOLO con la partición agrupada, y la submuestra fija `train93`), que no se versiona.

## Ejecución

Las tablas y figuras de resultados se regeneran sin GPU ni dataset:

```bash
pip install -r requirements_analisis.txt
python analisis_e2.py results/e2/corridas results/e2/corridas.csv results/e2/analisis
python analisis_rq4.py results/e2/corridas results/e2/analisis
# RQ3, calibración, robustez y latencia: necesitan preds_test.json (los de más de 5 MB no se versionan),
# datos_inst/coco y la salida de robustez_latencia_e2.py (GPU)
python analisis_extra_e2.py results/e2/corridas results/e2/corridas.csv datos_inst/coco results/e2/robustez_latencia results/e2/analisis_extra
python analisis_extra2_e2.py results/e2/corridas results/e2/corridas.csv datos_inst/coco results/e2/robustez_latencia \
    results/e2/analisis results/e2/analisis_extra results/e2/analisis_extra2
```

El notebook de resultados ejecuta ese mismo script y no entrena nada: lee `results/e2/corridas/`. Para reentrenar, sigue `ENTRENAMIENTO_E2.md`.

## Estructura del repositorio

```text
index.md, _config.yml, _toc.yml   libro (Jupyter Book)
informe/                          capítulos: literatura, reproducibilidad, exploratorios, conclusiones y pendientes
notebooks/resultados_e2.ipynb     resultados e inferencia, ya ejecutado
preregistro_E2.md                 preregistro
ENTRENAMIENTO_E2.md               protocolo y comandos de entrenamiento
entrenar_e2.py, src/              código de entrenamiento (wdsd_e2, wdsd_inst, wdsd_e1)
analisis_e2.py                    análisis estadístico (RQ1, RQ2, Friedman)
analisis_rq4.py                   RQ4: brecha entre entrenamiento y validación
analisis_extra_e2.py              exploratorios: RQ3, calibración, tamaños de efecto, tablas de robustez y latencia
analisis_extra2_e2.py             exploratorios: calibración completa, varianza, Pareto, errores compartidos, incertidumbre
robustez_latencia_e2.py           robustez y latencia de los 13 modelos (GPU; se relanza en cada entorno con --entornos)
ablacion_e2.py, analisis_ablacion_e2.py   ablación de Mask R-CNN (GPU) y su análisis
sanidad_e2.py                     prueba de sanidad con etiquetas permutadas
auditoria_fuga_e2.py              auditoría de fuga de la partición agrupada
paper_guia_e2.py, analisis_paper_guia_e2.py, criterio_paper_guia_E2.md   réplica del paper guía y su limitación
interpretabilidad_e2.py           mapas de oclusión de los 3 mejores (GPU) y su análisis (--analizar)
taxonomia_errores_e2.py           taxonomía de errores de los 3 mejores (necesita preds_test.json y datos_inst/coco)
literatura/e2/                    búsquedas, cribado, PRISMA, puntaje y hoja de extracción
results/e2/                       corridas, búsqueda, prueba de humo y análisis
```
