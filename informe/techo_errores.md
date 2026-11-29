# Techo de desempeño y taxonomía de errores

Este capítulo cubre §12.1 y §12.3 del enunciado.

## Techo de desempeño y distancia γ (§12.1)

**Cota de referencia: el acuerdo entre anotaciones del E1.** El EDA del E1 comparó los polígonos COCO del dataset con sus máscaras PNG. El acuerdo fue:
- **F1 de 0,9995** con IoU ≥ 0,5;
- 0,906 con IoU ≥ 0,75.

El preregistro §2 tomó esa cifra como techo.

$$\gamma = \frac{s_{techo} - s_{mejor}}{s_{techo} - s_{base}} = \frac{0{,}9995 - 0{,}726}{0{,}9995 - 0} = 0{,}27$$

- $s_{mejor}$ es Mask R-CNN (F1 por grupo de 0,726).
- $s_{base}$ es el baseline trivial (máscara vacía, F1 = 0).
- Si se toma como base el baseline clásico (0,018), γ es 0,28.

**Lectura.**
- Queda sin cubrir el **27 % del margen total**. Según la Sección 12.1, un γ de ese tamaño indica espacio real para modelos mejores o más datos; no es un problema saturado.
- Ese margen está concentrado en los tornillos pequeños:
  - recall del tercil pequeño: 0,31 en el mejor modelo;
  - 100 de los 389 tornillos de test los pierden los 13 modelos (capítulo 5).

**Límites de la cota.**
- COCO y PNG no son anotaciones independientes (lo declara el E1), así que 0,9995 es un **techo optimista**. Un techo con reanotación independiente sería más bajo, y γ también.
- No se reanotó una submuestra: el equipo no tiene un segundo anotador.
- Hay ruido de etiqueta conocido: en el grupo de test 9 aparecen tornillos reales del banco que no están anotados (capítulo 5.4). Eso cuenta como falso positivo y baja el F1 de todos los modelos por igual.

## Taxonomía de errores (§12.3)

**Script:** `taxonomia_errores_e2.py` (salidas en `results/e2/taxonomia/`).

**Muestra.** Los tres mejores modelos (Mask R-CNN, HTC y Cascade), con 5 semillas cada uno.
- Se clasifican **todos** sus errores en test: 2525 falsos negativos y 2195 falsos positivos.
- Eso supera ampliamente los 100 casos por modelo que pide el enunciado.

**Cómo se asigna la categoría.** Por reglas fijadas antes de contar, no por etiquetado manual. Se usa el mismo emparejamiento que la métrica primaria:
- predicciones sobre el umbral de val de cada corrida;
- emparejamiento húngaro por IoU de máscara;
- acierto si IoU ≥ 0,5.

**Categorías.** Son mutuamente excluyentes:

| Categoría | Regla |
|---|---|
| FN-omitido | Ninguna predicción guardada cubre el tornillo con IoU ≥ 0,1 (o solo bajo el umbral, con IoU < 0,5) |
| FN-confianza | Ninguna predicción sobre el umbral lo cubre, pero una bajo el umbral tiene IoU ≥ 0,5 |
| FN-localización | Una predicción sobre el umbral lo cubre con 0,1 ≤ IoU < 0,5 |
| FP-fondo | IoU < 0,1 con todos los tornillos; incluye tornillos reales sin anotar |
| FP-localización | 0,1 ≤ IoU < 0,5 con algún tornillo |
| FP-duplicado | IoU ≥ 0,5 con un tornillo que ya emparejó otra predicción |

**Intervalos.** IC 95 % por bootstrap de grupos de escena (2000 remuestreos), con las 5 semillas juntas.

**Tabla 12.1.** Proporción de cada categoría dentro de los FN y dentro de los FP.

| Categoría | Mask R-CNN | HTC | Cascade |
|---|---|---|---|
| FN-omitido | 0,49 [0,32; 0,68] | 0,42 [0,25; 0,58] | 0,52 [0,30; 0,74] |
| FN-confianza | 0,38 [0,28; 0,48] | 0,42 [0,35; 0,53] | 0,38 [0,22; 0,53] |
| FN-localización | 0,13 [0,03; 0,24] | 0,16 [0,05; 0,29] | 0,10 [0,03; 0,19] |
| *Total FN (5 semillas)* | *843* | *818* | *864* |
| FP-fondo | 0,78 [0,66; 0,94] | 0,80 [0,63; 0,94] | 0,82 [0,66; 0,94] |
| FP-localización | 0,21 [0,06; 0,32] | 0,19 [0,06; 0,35] | 0,18 [0,06; 0,34] |
| FP-duplicado | 0,015 [0,004; 0,033] | 0,007 [0,000; 0,017] | 0,002 [0,000; 0,005] |
| *Total FP (5 semillas)* | *676* | *938* | *581* |

**Por tamaño** (`taxonomia_por_tercil.csv`):
- En los tres modelos, **el 70–74 % de los FN-omitidos son tornillos del tercil pequeño**. Por ejemplo, en Mask R-CNN son 290 de 415.
- Los FN-confianza también se concentran en el tercil pequeño: 190 de 323 en Mask R-CNN.

**Lectura (inferido).**
1. **Cerca de la mitad de los tornillos perdidos no los ve ninguna predicción.**
   - Son sobre todo tornillos pequeños.
   - Un umbral más bajo no los recupera: es un problema de **asignación y representación de objetos diminutos**.
   - Es la limitación que motiva el mecanismo de asignación SGW del E3.
2. **Alrededor del 40 % de los FN sí se detectan, pero con un score bajo el umbral.**
   - Un mejor ordenamiento o calibración del score podría recuperar parte de ellos.
   - Va en línea con el ECE alto de Mask R-CNN (0,17).
3. **Los errores de localización son minoría** (10–16 % de los FN), aunque más de lo que el F1 sugiere. Con objetos de 10 px, 1–2 px de error bastan para bajar de IoU 0,5.
4. **Casi todos los FP son de fondo** (78–82 %).
   - Parte de ellos son tornillos reales sin anotar (grupo 9, capítulo 5.4).
   - Separar los dos casos exige revisar a mano, y no se hizo.
5. **Los duplicados son despreciables** (< 2 %): el NMS y el emparejamiento funcionan.

**Límites.**
- Las categorías se asignan por reglas geométricas. No distinguen un "fondo" real de un tornillo sin anotar, ni los errores por oclusión o reflejo.
- Esa revisión manual de una muestra estratificada queda declarada como pendiente.
- El análisis de errores compartidos entre los 13 modelos está en el capítulo 5: un 74 % de los errores de los tres mejores es común a los tres.
