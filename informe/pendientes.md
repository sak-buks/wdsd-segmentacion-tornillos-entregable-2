# Alcance y limitaciones

Este anexo resume qué cubre el informe y qué decisiones de alcance condicionan sus conclusiones.

## Qué cubre

- **Literatura:**
  - revisión con PRISMA, puntaje y Top 10 (capítulo 2);
  - hoja de extracción y valoración de calidad de los 64 estudios (capítulo 2.1);
  - ficha de cada modelo, preentrenamiento, matriz comparativa y gap (capítulo 2.2).
- **Protocolo:**
  - preregistro fechado (tag `e2-preregistro`);
  - prueba de humo y piloto de tiempo;
  - búsqueda de hiperparámetros con el mismo presupuesto para todos (42 corridas).
- **Benchmark:**
  - 70 corridas finales (14 modelos × 5 semillas) más la máscara vacía, sin fallos técnicos y en la misma GPU;
  - análisis confirmatorio de RQ1, RQ2 y RQ4 (capítulo 4).
- **Ruta del tipo de problema** (capítulo 5): RQ3, calibración, robustez, latencia y costo, varianza, Pareto, errores compartidos, incertidumbre, ablación, sanidad, auditoría de fuga, paper guía, interpretabilidad, análisis cualitativo, amenazas, techo de desempeño y taxonomía de errores.
- **Reproducibilidad:** checklist del Apéndice B y prueba de entorno limpio (anexo de reproducibilidad).

## Decisiones de alcance

| Tema | Decisión | Efecto en las conclusiones |
|---|---|---|
| Techo de desempeño (§12.1) | Se usa el acuerdo entre las anotaciones COCO y PNG del E1 (F1 0,9995) | El techo es optimista, así que γ = 0,27 es una cota superior del margen sin cubrir |
| Taxonomía de errores (§12.3) | Se clasifican todos los errores de los tres mejores modelos con reglas geométricas fijadas antes de contar | No se separa un falso positivo de fondo real de un tornillo sin anotar |
| Hoja de extracción (§3.1) | Se extrae de título y resumen, con revisión humana de las marcas que sostienen el gap | Un 0 significa "no declarado en el resumen"; el gap se formula como refutable |
| Cribado y extracción | Un solo revisor, con asistencia de IA en la lectura de título y resumen | Sin kappa de Cohen |
| Entorno | Entornos congelados con versiones exactas; `Dockerfile` y `reproducir_e2.sh` solo para el análisis | El análisis y el libro se reproducen sin GPU con un comando; el entrenamiento necesita los entornos congelados |

## Qué limita las conclusiones

- Mask2Former tuvo una corrida inestable (semilla 46). Se reporta, no se excluye: el preregistro solo permite excluir por fallo técnico.
- Con δ = 0.20, heredado del E1 y fijado allí después de ver resultados, la regla de decisión llama «equivalentes» a modelos que son peores. Por eso las tablas muestran también la dirección y el IC de cada diferencia.
- Familia, marco de software y presupuesto de entrenamiento están mezclados en la comparación de familias (RQ2); la prueba no identifica la causa.
- Seis épocas para todos los modelos: YOLOv8, YOLO11, YOLO26 y Mask2Former siguen mejorando en la última época y se declaran subentrenados (sección 4.9).
