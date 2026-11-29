# Análisis por modelo, matriz comparativa y gap

Este capítulo cubre §3.3 y §3.4 del enunciado. Por cada modelo del Top 10 se dan su referencia, una ficha técnica y lo que pasó al entrenarlo sobre WDSD. Después vienen la tabla de preentrenamiento, la matriz comparativa, las tendencias y el gap de investigación.

**De dónde salen las cifras:**
- **Costo** (parámetros y GFLOPs por imagen de 1280×720): medido aquí en la RTX 3060 (`results/e2/analisis_extra/latencia_tabla.csv`). En YOLOv7 y YOLOv9 los GFLOPs vienen del repo, escalados de 640² a 1280×720 (× 2,25).
- **AP en COCO:** viene de la configuración de referencia del repositorio usado (`literatura/e2/lista_larga_E2.csv`). No siempre coincide con la tabla del paper.
- **Resultados en WDSD:** F1 por grupo en test, media de 5 semillas (capítulo 4).
- **DOI:** verificados en Crossref el 2026-11-28.

**Un punto común a todos.** Ninguno de los diez papers reporta varianza entre semillas ni pruebas de significancia en sus tablas principales: todos comparan un solo número de AP en COCO val. Es el principal sesgo de reporte de esta literatura y motiva el gap (§3.4).

**Arquitectura definida.** Los diez papers definen su arquitectura (capas, dimensiones y configuración publicada). Por eso la búsqueda en dos fases de §14 no aplica (preregistro §6).

## Fichas por modelo

### 1. Mask2Former

**Referencia:** Cheng, B., Misra, I., Schwing, A. G., Kirillov, A. y Girdhar, R. (2022). Masked-attention Mask Transformer for Universal Image Segmentation. *CVPR*, 1290–1299. <https://doi.org/10.1109/CVPR52688.2022.00135>

**Familia:** Q, consultas (transformer de máscaras).

```text
imagen → ResNet-50 → decodificador de píxeles (atención deformable multiescala)
       → decodificador transformer: 100 consultas × 9 capas, atención enmascarada por la máscara previa
       → por consulta: clase + máscara (producto punto consulta · rasgos de píxel) → emparejamiento húngaro
```

**Formulación.**
- Atención enmascarada: $X_l = \mathrm{softmax}(\mathcal{M}_{l-1} + Q_l K_l^\top) V_l + X_{l-1}$.
  - $\mathcal{M}_{l-1}(x,y)$ vale 0 donde la máscara predicha en la capa anterior supera 0,5, y $-\infty$ en el resto.
- Pérdida: $\mathcal{L} = \lambda_{ce}\mathcal{L}_{ce} + \lambda_{dice}\mathcal{L}_{dice} + \lambda_{cls}\mathcal{L}_{cls}$, calculada sobre K puntos muestreados en vez de la máscara completa.

**Innovación.**
- Restringe la atención a la región de cada objeto, en lugar de atender toda la imagen como DETR o MaskFormer.
- Usa una sola arquitectura para segmentación semántica, de instancias y panóptica.

**Paper:**
- Datos: COCO, ADE20K, Cityscapes y Mapillary.
- AP de máscara en COCO: 42,9 (R50, 50 épocas, MMDetection).
- No reporta varianza ni significancia.

**Costo:**
- 44,0 M de parámetros y 469 GFLOPs.
- Complejidad $O(HW)$ en el decodificador de píxeles y $O(N \cdot HW)$ por capa en la atención enmascarada, con N = 100 consultas.
- Receta original: 50 épocas en 8 GPU. Aquí, 47,7 min por corrida.

**Fortalezas:** el mejor AP en COCO del Top 10 y sin anclas ni NMS.

**Limitaciones:**
- Es el más lento: 250 ms por imagen y 2,4 GB de GPU.
- Lote 1 con acumulación en 6 GB.
- Pocas consultas para objetos diminutos.

**En WDSD:**
- F1 de 0,545 ± 0,143; una semilla colapsó.
- Recall del tercil pequeño de 0,12.
- ECE de 0,22, el peor calibrado.
- Subentrenado con 6 épocas (sección 4.9).

**Sesgo de reporte:** compara con baselines con recetas distintas (MaskFormer con otras épocas) y con una sola corrida.

### 2. YOLOv7-seg

**Referencia:** Wang, C.-Y., Bochkovskiy, A. y Liao, H.-Y. M. (2023). YOLOv7: Trainable Bag-of-Freebies Sets New State-of-the-Art for Real-Time Object Detectors. *CVPR*, 7464–7475. <https://doi.org/10.1109/CVPR52729.2023.00721>

**Familia:** P, prototipos (una etapa).

```text
imagen → backbone E-ELAN → cuello PAN → cabeza de detección por escala (caja, clase, k coeficientes)
                                      → rama de prototipos (k mapas a 1/4)
máscara_i = σ(P · c_i) recortada a la caja i → NMS
```

**Formulación.**
- Máscara por instancia: $m_i = \sigma(P\,c_i)$, con $P \in \mathbb{R}^{H/4 \times W/4 \times k}$ los prototipos y $c_i \in \mathbb{R}^k$ los coeficientes predichos para la instancia, al estilo YOLACT.
- Reparametrización: las ramas paralelas de entrenamiento se funden en una sola convolución para inferencia.

**Innovación:**
- E-ELAN, que amplía la red controlando la ruta de gradiente más corta.
- Asignación de etiquetas guiada por la cabeza principal (*lead-guided*), de grueso a fino.
- Reparametrización planificada.

**Paper:**
- Datos: COCO, con la rama de segmentación publicada en el repositorio (rama u7), no en el paper.
- AP de máscara: 40,5 (repo, 640 px).
- No reporta varianza ni significancia.

**Costo:**
- 37,9 M de parámetros y 319 GFLOPs.
- Complejidad $O(HW)$.
- Aquí, 24,6 min por corrida.

**Fortalezas:** el mejor de la familia P en WDSD y el mejor recall del tercil pequeño de los 13 modelos (0,37).

**Limitaciones:**
- Lote 1 en 6 GB.
- La segmentación no está descrita en el paper.
- Los prototipos a 1/4 de resolución limitan el detalle en objetos de 10 px.

**En WDSD:** F1 de 0,638 ± 0,030 y ECE de 0,11.

**Sesgo de reporte:** compara contra versiones de YOLO con recetas propias de cada autor.

### 3. YOLOv9-seg (GELAN-C)

**Referencia:** Wang, C.-Y., Yeh, I.-H. y Liao, H.-Y. M. (2024). YOLOv9: Learning What You Want to Learn Using Programmable Gradient Information. *ECCV 2024*, LNCS. <https://doi.org/10.1007/978-3-031-72751-1_1>

**Familia:** P, prototipos.

```text
imagen → GELAN (bloques ELAN generalizados) → cuello → cabezas (caja, clase, coeficientes) + prototipos
entrenamiento: rama auxiliar reversible (PGI) que aporta gradiente y se descarta en inferencia
```

**Formulación.**
- PGI añade una rama auxiliar que reconstruye información para mitigar el cuello de botella de información, $I(X;X) \ge I(X; f_\theta(X))$, y aporta gradientes fiables a las capas profundas.
- La máscara se arma con prototipos, igual que en YOLOv7.

**Innovación:** PGI y GELAN.

**Paper:**
- Datos: COCO.
- AP de máscara: 42,4 (gelan-c-seg, 640 px).
- No reporta varianza ni significancia.

**Costo:**
- 27,6 M de parámetros y 324 GFLOPs.
- Complejidad $O(HW)$.
- Aquí, 26,5 min por corrida.

**Fortalezas:** buen AP en COCO con menos parámetros que YOLOv7.

**Limitaciones:** en WDSD es el peor de la familia P: F1 de 0,405 ± 0,038 y recall pequeño de 0,10. El lote 1 hace inestable la BatchNorm (limitación declarada).

**Sesgo de reporte:** la rama de segmentación se documenta solo en el repositorio.

### 4. YOLO26n-seg

**Referencia:** Jocher, G., Qiu, J. *et al.* (2026). *Ultralytics YOLO26* (software, versión 8.4.207 usada aquí). <https://github.com/ultralytics/ultralytics>. No hay paper con revisión por pares; la citación se tomó de Google Scholar (lista larga).

**Familia:** P, prototipos.

```text
imagen → backbone C3k2 + atención → cuello → cabeza uno-a-uno (sin NMS) + prototipos → máscaras
```

**Formulación.**
- Prototipos como en YOLOv7.
- Según la documentación del software: regresión de caja sin DFL, inferencia de extremo a extremo sin NMS y una asignación de etiquetas orientada a objetos pequeños.

**Innovación:** inferencia de extremo a extremo sin NMS en un modelo nano.

**Paper:**
- Datos: COCO.
- AP de máscara: 33,9 (n, 640 px).
- No reporta varianza ni significancia.

**Costo:**
- 3,1 M de parámetros y 21 GFLOPs.
- Latencia de 29 ms; está en la frontera de Pareto.
- Aquí, 8,1 min por corrida.

**Fortalezas:**
- El mejor de los modelos nano en WDSD: F1 de 0,569 ± 0,020.
- ECE de 0,045, bien calibrado.

**Limitaciones:**
- Recall pequeño de 0,17.
- Sin paper revisado, así que la arquitectura solo se puede verificar en el código.

**Sesgo de reporte:** las cifras las publica el fabricante del software.

### 5. YOLO11n-seg

**Referencia:** Jocher, G. y Qiu, J. (2024). *Ultralytics YOLO11* (software). <https://github.com/ultralytics/ultralytics>. Sin paper revisado; se usa el registro de Zenodo compartido con YOLOv8 (lista larga).

**Familia:** P, prototipos.

```text
imagen → backbone C3k2 + C2PSA (autoatención espacial) → cuello PAN → cabeza desacoplada + prototipos → NMS
```

**Formulación:** prototipos más coeficientes; bloque C2PSA con autoatención sobre el mapa más profundo.

**Innovación:** bloques C3k2 y C2PSA sobre YOLOv8, con menos parámetros.

**Paper:**
- Datos: COCO.
- AP de máscara: 32,0 (n, 640 px).
- No reporta varianza ni significancia.

**Costo:**
- 2,9 M de parámetros y 22 GFLOPs.
- Latencia de 29 ms.
- Aquí, 5,2 min por corrida.

**Fortalezas:** el modelo más pequeño, con ECE de 0,041 (el mejor calibrado).

**Limitaciones:**
- F1 de 0,530 ± 0,047 y recall pequeño de 0,13.
- Subentrenado con 6 épocas.

**Sesgo de reporte:** el mismo que en YOLO26.

### 6. Cascade Mask R-CNN

**Referencia:** Cai, Z. y Vasconcelos, N. (2021). Cascade R-CNN: High Quality Object Detection and Instance Segmentation. *IEEE TPAMI*, 43(5), 1483–1498. <https://doi.org/10.1109/TPAMI.2019.2956516>

**Familia:** R, dos etapas.

```text
imagen → ResNet-50 + FPN → RPN → RoIAlign
       → etapa 1 (IoU 0,5) → etapa 2 (IoU 0,6) → etapa 3 (IoU 0,7): cada una refina la caja de la anterior
       → cabeza de máscara por etapa
```

**Formulación.**
- $f(x,b) = f_T \circ f_{T-1} \circ \dots \circ f_1(x,b)$, donde cada $f_t$ se entrena con umbral de IoU $u_t$ creciente ($u_t \in \{0{,}5;\ 0{,}6;\ 0{,}7\}$).
- Pérdida por etapa: $\mathcal{L}(x_t,g) = \mathcal{L}_{cls}(h_t(x_t),y_t) + \lambda[y_t \ge 1]\,\mathcal{L}_{loc}(f_t(x_t,b_t),g)$.

**Innovación:** resuelve el desajuste entre la calidad de las propuestas en entrenamiento y en inferencia mediante etapas de calidad creciente.

**Paper:**
- Datos: COCO, VOC, KITTI, CityPersons y WiderFace.
- AP de máscara: 35,9 (R50 1x, MMDetection).
- No reporta varianza ni significancia.

**Costo:**
- 77,0 M de parámetros y 449 GFLOPs.
- Complejidad $O(HW) + O(T \cdot R)$, con R RoI.
- Receta original de 12 épocas. Aquí, 23,3 min por corrida.

**Fortalezas:** la DE entre semillas más baja (0,006) y F1 de 0,723, prácticamente igual a Mask R-CNN.

**Limitaciones:**
- Los umbrales de IoU altos castigan a los objetos de 10 px, donde un desplazamiento de 2 px hunde el IoU.
- Recall pequeño de 0,28.

**Sesgo de reporte:** compara con detectores de una sola corrida y receta propia.

### 7. HTC (Hybrid Task Cascade)

**Referencia:** Chen, K. *et al.* (2019). Hybrid Task Cascade for Instance Segmentation. *CVPR*, 4969–4978. <https://doi.org/10.1109/CVPR.2019.00511>

**Familia:** R, dos etapas.

```text
imagen → ResNet-50 + FPN → RPN → 3 etapas en cascada, con caja y máscara intercaladas:
  caja_t → máscara_t (recibe los rasgos de máscara_{t-1}: flujo de información de máscara)
(la variante usada aquí no tiene la rama semántica: htc-without-semantic)
```

**Formulación.**
- $m_t = \mathcal{M}_t\big(\mathcal{F}(x, \hat r_t) + \mathcal{G}_t(m_{t-1}^-)\big)$: la cabeza de máscara de la etapa t suma los rasgos transformados de la máscara anterior.
- La caja de la etapa t se calcula antes que su máscara.

**Innovación:** intercala detección y segmentación y pasa información de máscara entre etapas.

**Paper:**
- Datos: COCO (ganador del desafío de 2018).
- AP de máscara: 37,4 (R50 1x).
- No reporta varianza ni significancia.

**Costo:**
- 77,2 M de parámetros y 750 GFLOPs, el más caro.
- Latencia de 201 ms.
- Aquí, 27,4 min por corrida.

**Fortalezas:** F1 de 0,724 ± 0,017 y el mejor recall del tercil pequeño entre los modelos de dos etapas (0,32).

**Limitaciones:** el costo; la rama semántica se quitó por falta de anotación semántica (los pesos de COCO se cargan sin ella).

**Sesgo de reporte:** sus mejores cifras combinan varios trucos (DCN, entrenamiento multiescala y ensamble).

### 8. PointRend

**Referencia:** Kirillov, A., Wu, Y., He, K. y Girshick, R. (2020). PointRend: Image Segmentation As Rendering. *CVPR*, 9799–9808. <https://doi.org/10.1109/CVPR42600.2020.00982>

**Familia:** R, dos etapas.

```text
Mask R-CNN (máscara gruesa 7×7) → subdivisión adaptativa: en cada paso ×2 de resolución,
  se eligen los N puntos más inciertos → MLP sobre [rasgo fino de P2 ; predicción gruesa] → etiqueta del punto
```

**Formulación.**
- Incertidumbre del punto: $|p(x) - 0{,}5|$, de modo que se refinan los puntos con probabilidad cercana a 0,5.
- En entrenamiento se sobremuestrean $kN$ puntos y se conservan $\beta N$ inciertos ($k = 3$, $\beta = 0{,}75$).

**Innovación:** trata la segmentación como renderizado y gasta cómputo solo en los bordes.

**Paper:**
- Datos: COCO y Cityscapes.
- AP de máscara: 36,3 (R50 1x).
- No reporta varianza ni significancia.

**Costo:**
- 55,8 M de parámetros y 376 GFLOPs.
- Aquí, 17,5 min por corrida.

**Fortalezas:** bordes más finos en objetos grandes.

**Limitaciones:**
- Un tornillo de 10 px tiene casi todo su contorno en el borde, así que el refinamiento aporta poco.
- F1 de 0,701 ± 0,019 y recall pequeño de 0,28.

**Sesgo de reporte:** su mejora se mide en AP con anotaciones de mayor calidad (LVIS), no solo en COCO.

### 9. Mask Scoring R-CNN

**Referencia:** Huang, Z., Huang, L., Gong, Y., Huang, C. y Wang, X. (2019). Mask Scoring R-CNN. *CVPR*, 6402–6411. <https://doi.org/10.1109/CVPR.2019.00657>

**Familia:** R, dos etapas.

```text
Mask R-CNN → cabeza MaskIoU: [rasgo RoI ; máscara predicha] → convoluciones + FC → IoU estimado
score final = score de clase × IoU estimado
```

**Formulación:** $s_{mask} = s_{cls} \cdot s_{iou}$, donde $s_{iou}$ se aprende con regresión $\ell_2$ al IoU real entre la máscara predicha y la anotada.

**Innovación:** alinea el score con la calidad de la máscara, no solo con la clase.

**Paper:**
- Datos: COCO.
- AP de máscara: 36,0 (R50 1x).
- No reporta varianza ni significancia.

**Costo:**
- 60,2 M de parámetros y 376 GFLOPs.
- Aquí, 17,7 min por corrida.

**Fortalezas:**
- F1 de 0,716 ± 0,010 y el mejor F1 en val del Top 10 (0,792).
- ECE de 0,075: el score de máscara está mejor calibrado que el de Mask R-CNN (0,166), como predice el paper.

**Limitaciones:** el IoU estimado es ruidoso en objetos diminutos.

**Sesgo de reporte:** la ganancia en AP viene del reordenamiento del score, que el F1 a un umbral fijo aprovecha menos.

### 10. CondInst

**Referencia:** Tian, Z., Shen, C. y Chen, H. (2020). Conditional Convolutions for Instance Segmentation. *ECCV 2020*, LNCS. <https://doi.org/10.1007/978-3-030-58452-8_17>

**Familia:** K, kernels dinámicos.

```text
imagen → ResNet-50 + FPN → FCOS (una etapa, sin anclas): por ubicación, clase + caja + parámetros θ_i
       → rama de máscara compartida (rasgos a 1/8 + coordenadas relativas a la instancia)
       → cabeza dinámica de 3 convoluciones 1×1 con pesos θ_i → máscara de la instancia i
```

**Formulación:** $m_i = \mathrm{MaskHead}\big([\tilde F_{mask};\, \mathrm{coord}_i];\ \theta_i\big)$, con $\theta_i$ (169 parámetros) generados por la red para cada instancia.

**Innovación:** no usa RoI ni cajas para recortar; cada instancia tiene su propia cabeza de máscara.

**Paper:**
- Datos: COCO.
- AP de máscara: 36,0 (R50, 90k iteraciones).
- No reporta varianza ni significancia.

**Costo:**
- 34,0 M de parámetros y 413 GFLOPs.
- Aquí, 17,7 min por corrida.

**Fortalezas:**
- Sin RoIAlign, la máscara no queda limitada a 28×28.
- El más robusto al ruido (índice de 0,94).

**Limitaciones:**
- La rama de máscara a 1/8 pierde objetos de menos de 8 px.
- F1 de 0,607 ± 0,009 y recall pequeño de 0,16.

**Sesgo de reporte:** compara con Mask R-CNN con recetas de distinto número de iteraciones.

## Preentrenamiento por modelo

Todos parten de pesos de COCO train2017 (118 mil imágenes y 80 clases). Los backbones vienen preentrenados en ImageNet-1k. Ninguno usa datos de tornillos. La fuente exacta está en `src/wdsd_e2/registro.py`.

| Modelo | Pesos de partida | Fuente | Licencia del código |
|---|---|---|---|
| Mask2Former R50 | `mask2former_r50_8xb2-lsj-50e_coco` (COCO) | MMDetection v3.0 | Apache-2.0 |
| YOLOv7-seg | `yolov7-seg.pt` (COCO) | repo oficial (rama u7) | GPL-3.0 |
| YOLOv9-seg | `gelan-c-seg.pt` (COCO) | repo oficial | GPL-3.0 |
| YOLO26n-seg | `yolo26n-seg.pt` (COCO) | ultralytics 8.4.207 | AGPL-3.0 |
| YOLO11n-seg | `yolo11n-seg.pt` (COCO) | ultralytics 8.4.207 | AGPL-3.0 |
| Cascade Mask R-CNN R50 | `cascade_mask_rcnn_r50_fpn_1x_coco` | MMDetection v2.0 | Apache-2.0 |
| HTC R50 | `htc_r50_fpn_1x_coco` (se descarta la rama semántica) | MMDetection v2.0 | Apache-2.0 |
| PointRend R50 | `point_rend_r50_caffe_fpn_mstrain_1x_coco` | MMDetection v2.0 | Apache-2.0 |
| MS R-CNN R50 | `ms_rcnn_r50_caffe_fpn_1x_coco` | MMDetection v2.0 | Apache-2.0 |
| CondInst R50 | `condinst_r50_fpn_ms-poly-90k_coco_instance` | MMDetection v3.0 | Apache-2.0 |
| Mask R-CNN R50 (E1) | `MaskRCNN_ResNet50_FPN_Weights` (COCO) | torchvision | BSD-3 |
| YOLOv8n-seg (E1) | `yolov8n-seg.pt` (COCO) | ultralytics 8.4.207 | AGPL-3.0 |
| SOLOv2 R50 (E1) | `solov2_r50_fpn_1x_coco` | MMDetection v2.0 | Apache-2.0 |

**Con y sin preentrenamiento.** Solo se midió en el mejor modelo (Mask R-CNN, ablación del capítulo 5.1). Partir solo del backbone de ImageNet, en vez del detector de COCO, baja el F1 unos 0,04. No se puede descartar que parte de la ventaja de la familia R venga de que sus pesos de COCO son más grandes (R50 completo frente a modelos nano).

## Matriz comparativa (§3.4)

Datos requeridos: todos necesitan máscaras de instancia y parten de COCO. Las métricas son de WDSD test, con media de 5 semillas.

| Modelo | Familia | Parám. (M) | GFLOPs | F1 ± DE | AP máscara | Recall pequeño | ECE | Fortaleza principal | Limitación principal |
|---|---|---|---|---|---|---|---|---|---|
| HTC | R | 77,2 | 750 | 0,724 ± 0,017 | 0,246 | 0,32 | 0,11 | Mejor AP de máscara | El más caro |
| Cascade | R | 77,0 | 449 | 0,723 ± 0,006 | 0,239 | 0,28 | 0,10 | El más estable entre semillas | IoU alto castiga lo diminuto |
| MS R-CNN | R | 60,2 | 376 | 0,716 ± 0,010 | 0,233 | 0,30 | 0,075 | Score mejor calibrado | IoU estimado ruidoso |
| PointRend | R | 55,8 | 376 | 0,701 ± 0,019 | 0,233 | 0,28 | 0,13 | Bordes finos | Poco útil en objetos de 10 px |
| YOLOv7-seg | P | 37,9 | 319 | 0,638 ± 0,030 | 0,151 | 0,37 | 0,11 | Mejor recall pequeño de todos | Lote 1 en 6 GB |
| CondInst | K | 34,0 | 413 | 0,607 ± 0,009 | 0,163 | 0,16 | 0,098 | Robusto al ruido | Máscara a 1/8 |
| YOLO26n | P | 3,1 | 21 | 0,569 ± 0,020 | 0,113 | 0,17 | 0,045 | Pareto: costo mínimo | Recall pequeño bajo |
| Mask2Former | Q | 44,0 | 469 | 0,545 ± 0,143 | 0,147 | 0,12 | 0,22 | Mejor AP en COCO | Inestable, lento y subentrenado |
| YOLO11n | P | 2,9 | 22 | 0,530 ± 0,047 | 0,108 | 0,13 | 0,041 | El más liviano y mejor calibrado | Subentrenado |
| YOLOv9-seg | P | 27,6 | 324 | 0,405 ± 0,038 | 0,043 | 0,10 | 0,15 | Buen AP en COCO | Peor de la familia P aquí |
| *Mask R-CNN (E1)* | R | 43,9 | 392 | 0,726 ± 0,012 | 0,220 | 0,31 | 0,17 | Mejor F1 y en la frontera de Pareto | Sobreconfiado |

**Tendencias:**
1. **El ranking de COCO no se transfiere a tornillos de 10 px.** Mask2Former y YOLOv9, los dos mejores en COCO, quedan 10.º y 12.º de 13 en WDSD. Los cuatro primeros son de dos etapas con FPN y anclas de 8 px.
2. **Transformers frente a CNN.** El único modelo por consultas es el más inestable, el más lento y el peor calibrado. Con 744 imágenes y 6 épocas no alcanza a converger; es una limitación del presupuesto, no solo de la arquitectura.
3. **Eficiencia.** Los YOLO nano cuestan 20 veces menos GFLOPs, pero pierden unos 0,16 de F1 y la mitad del recall pequeño. Solo Mask R-CNN y YOLO26 son no dominados en las cuatro medidas de costo; por parámetros también lo son YOLOv7, CondInst y YOLO11 (capítulo 5).
4. **Preentrenamiento.** Todos dependen de COCO; nadie en el Top 10 se preentrena con objetos diminutos.

**Reproducibilidad de la literatura** (hoja de extracción, capítulo 2.1):
- Solo 3 de los 64 estudios incluidos (4,7 %) mencionan código público en el resumen.
- Solo 7 (10,9 %) describen la partición.
- Entre los diez papers del Top 10, todos tienen código oficial o una implementación en MMDetection o ultralytics (criterio I del puntaje). Ninguno publica resultados por semilla.

## Gap de investigación

> **Ningún estudio incluido compara diez o más arquitecturas de segmentación de instancias sobre objetos de ~10 px con una partición agrupada por escena, varias semillas por modelo e inferencia estadística corregida por comparaciones múltiples.**

**Cómo se refuta.** Basta un estudio de `literatura/e2/extraccion_E2.csv` con `repeticiones = 1` y `prueba_entre_modelos = 1` sobre objetos pequeños. Hoy no hay ninguno:
- **Repeticiones:** 0 de 64 estudios declaran varias corridas.
- **Prueba entre modelos:** solo 1 de 64 (R0024: residuos de metal y vidrio, IC bootstrap por imagen, una sola corrida y sin objetos pequeños).
- **Objetos pequeños con prueba:** 0 estudios.

**Conexión con las preguntas de investigación:**
- RQ1 y RQ2 llenan el gap para WDSD: 13 modelos, 5 semillas, partición por escena, y Holm o Benjamini–Hochberg.
- RQ3 lo especializa al tercil de tornillos pequeños.

**Matiz.** La extracción se hizo desde título y resumen; un campo en 0 significa "no declarado en el resumen". Es posible que algún paper reporte semillas en el texto completo. Por eso el gap se formula como refutable y no como ausencia probada.
