# Tablas de las plantillas A.2 y A.3

Las dos tablas obligatorias del Apéndice A del enunciado, armadas por `plantillas_e2.py` desde los resultados de los capítulos 4 y 5 (no hay números nuevos). F1 = F1 de instancia por imagen con IoU ≥ 0,5, promediado por grupo de escena, en test.

## A.2 Tabla principal del benchmark

DE = desviación estándar entre las 5 semillas. IC 95 % = bootstrap de los 14 grupos de test. ECE = error de calibración esperado del score (10 bins fijos; menor es mejor). Robustez = área bajo la curva de F1 relativo al F1 limpio, con ruido gaussiano y con desenfoque (1 = no pierde nada; capítulo 5). Latencia = ms por imagen en la RTX 3060 (‡: medida con `val.py` de su repositorio, no comparable). Rango promedio = posición media entre los 14 modelos en los 14 grupos (Friedman; 1 = mejor). La máscara vacía no predice nada: F1 = 0 por definición.

| Tipo | Modelo | F1 por grupo (media ± DE) | IC 95 % | ECE | Robustez (ruido / desenfoque) | Costo (parámetros; GFLOPs; latencia) | Rango promedio |
|---|---|---|---|---|---|---|---|
| Baseline trivial | Máscara vacía | 0,000 ± 0,000 | [0,000, 0,000] | — | — | — | — |
| Baseline clásico | Regresión logística por píxel | 0,018 ± 0,004 | [0,005, 0,032] | — | — | — | 13,57 |
| Base E1 | Mask R-CNN | 0,726 ± 0,012 | [0,562, 0,864] | 0,166 | 0,89 / 0,60 | 43,9 M; 392 GFLOPs; 91 ms | 2,82 |
| Base E1 | YOLOv8-seg | 0,566 ± 0,032 | [0,417, 0,705] | 0,051 | 0,73 / 0,47 | 3,4 M; 27 GFLOPs; 29 ms | 9,32 |
| Base E1 | SOLOv2 | 0,231 ± 0,021 | [0,104, 0,366] | 0,107 | 0,86 / 0,71 | 46,2 M; 457 GFLOPs; 95 ms | 11,79 |
| Top 10 | HTC | 0,724 ± 0,017 | [0,557, 0,867] | 0,109 | 0,89 / 0,63 | 77,2 M; 750 GFLOPs; 193 ms | 2,96 |
| Top 10 | Cascade Mask R-CNN | 0,723 ± 0,006 | [0,558, 0,863] | 0,100 | 0,88 / 0,59 | 77,0 M; 449 GFLOPs; 127 ms | 3,57 |
| Top 10 | MS R-CNN | 0,716 ± 0,010 | [0,558, 0,851] | 0,075 | 0,87 / 0,57 | 60,2 M; 376 GFLOPs; 100 ms | 3,39 |
| Top 10 | PointRend | 0,701 ± 0,019 | [0,543, 0,837] | 0,133 | 0,85 / 0,52 | 55,8 M; 376 GFLOPs; 108 ms | 4,11 |
| Top 10 | YOLOv7-seg | 0,638 ± 0,030 | [0,517, 0,754] | 0,107 | 0,83 / 0,43 | 37,9 M; 319 GFLOPs; 56 ms ‡ | 6,93 |
| Top 10 | CondInst | 0,607 ± 0,009 | [0,444, 0,750] | 0,098 | 0,94 / 0,58 | 34,0 M; 413 GFLOPs; 101 ms | 7,32 |
| Top 10 | YOLO26-seg | 0,569 ± 0,020 | [0,417, 0,713] | 0,045 | 0,78 / 0,47 | 3,1 M; 21 GFLOPs; 30 ms | 8,71 |
| Top 10 | Mask2Former | 0,545 ± 0,143 | [0,402, 0,674] | 0,217 | 0,88 / 0,58 | 44,0 M; 469 GFLOPs; 249 ms | 9,43 |
| Top 10 | YOLO11-seg | 0,530 ± 0,047 | [0,386, 0,655] | 0,041 | 0,74 / 0,45 | 2,9 M; 22 GFLOPs; 31 ms | 9,64 |
| Top 10 | YOLOv9-seg | 0,405 ± 0,038 | [0,284, 0,535] | 0,151 | 0,86 / 0,44 | 27,6 M; 324 GFLOPs; 55 ms ‡ | 11,43 |

## A.3 Tabla de contrastes confirmatorios (RQ1)

Cada modelo del Top 10 frente al mejor baseline fuerte, elegido por validación (Mask R-CNN). H1: el modelo supera a Mask R-CNN (prueba unilateral), así que con diferencias negativas el p sin ajustar es cercano a 1. Corrección de Holm sobre los 10 contrastes. La decisión sigue la regla del preregistro con δ = 0,20: "equivalente" si el IC 95 % de la diferencia queda dentro de ±δ, "no concluyente" si lo cruza. **Esa regla llama "equivalentes" a modelos que son claramente peores** (por ejemplo CondInst, −0,119 con IC que excluye 0), porque δ es amplio; por eso la tabla muestra también la diferencia y su IC (limitación declarada en Alcance y pendientes).

| Contraste | Prueba y supuestos | Diferencia e IC 95 % | Tamaño de efecto | p sin ajustar | p Holm | Decisión frente a δ = 0,20 |
|---|---|---|---|---|---|---|
| HTC − Mask R-CNN | Wilcoxon pareado unilateral, 14 grupos (Shapiro p = 0,087; t pareado como sensibilidad, p = 0,618) | -0,002 [-0,017, 0,012] | d pareada -0,08; r biserial -0,05 | 0,5693 | 1,0000 | Equivalente |
| Cascade Mask R-CNN − Mask R-CNN | Wilcoxon pareado unilateral, 14 grupos (Shapiro p = 0,595; t pareado como sensibilidad, p = 0,593) | -0,002 [-0,022, 0,017] | d pareada -0,06; r biserial -0,16 | 0,6999 | 1,0000 | Equivalente |
| MS R-CNN − Mask R-CNN | Wilcoxon pareado unilateral, 14 grupos (Shapiro p = 0,839; t pareado como sensibilidad, p = 0,846) | -0,010 [-0,027, 0,007] | d pareada -0,28; r biserial -0,34 | 0,8606 | 1,0000 | Equivalente |
| PointRend − Mask R-CNN | Wilcoxon pareado unilateral, 14 grupos (Shapiro p = 0,030; t pareado como sensibilidad, p = 0,945) | -0,025 [-0,055, -0,000] | d pareada -0,46; r biserial -0,47 | 0,9335 | 1,0000 | Equivalente |
| YOLOv7-seg − Mask R-CNN | Wilcoxon pareado unilateral, 14 grupos (Shapiro p = 0,743; t pareado como sensibilidad, p = 0,990) | -0,088 [-0,148, -0,024] | d pareada -0,71; r biserial -0,66 | 0,9877 | 1,0000 | Equivalente |
| CondInst − Mask R-CNN | Wilcoxon pareado unilateral, 14 grupos (Shapiro p = 0,137; t pareado como sensibilidad, p = 0,999) | -0,119 [-0,176, -0,066] | d pareada -1,08; r biserial -1,00 | 0,9993 | 1,0000 | Equivalente |
| YOLO26-seg − Mask R-CNN | Wilcoxon pareado unilateral, 14 grupos (Shapiro p = 0,738; t pareado como sensibilidad, p = 1,000) | -0,157 [-0,212, -0,104] | d pareada -1,48; r biserial -1,00 | 0,9993 | 1,0000 | No concluyente |
| Mask2Former − Mask R-CNN | Wilcoxon pareado unilateral, 14 grupos (Shapiro p = 0,370; t pareado como sensibilidad, p = 1,000) | -0,181 [-0,242, -0,123] | d pareada -1,56; r biserial -1,00 | 1,0000 | 1,0000 | No concluyente |
| YOLO11-seg − Mask R-CNN | Wilcoxon pareado unilateral, 14 grupos (Shapiro p = 0,977; t pareado como sensibilidad, p = 1,000) | -0,196 [-0,251, -0,142] | d pareada -1,81; r biserial -1,00 | 1,0000 | 1,0000 | No concluyente |
| YOLOv9-seg − Mask R-CNN | Wilcoxon pareado unilateral, 14 grupos (Shapiro p = 0,993; t pareado como sensibilidad, p = 1,000) | -0,321 [-0,408, -0,238] | d pareada -1,92; r biserial -1,00 | 1,0000 | 1,0000 | No concluyente |
