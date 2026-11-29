# Alcance y pendientes

Estado del informe al 2026-11-28 (versión de entrega). Este libro presenta lo que está hecho y verificado. Lo que falta se lista aquí con el mismo criterio con que lo exige el enunciado del E2, para que ningún faltante quede implícito.

## Hecho (con evidencia en el repositorio)

- **Literatura:**
  - revisión, PRISMA y Top 10 (`literatura/e2/`);
  - hoja de extracción y valoración de calidad de los 64 estudios (capítulo 2.1);
  - ficha de cada modelo con DOI verificado, diagrama, formulación, innovación, costo y sesgo de reporte (capítulo 2.2);
  - tabla de preentrenamiento, matriz comparativa, tendencias y gap refutable (capítulo 2.2).
- **Preregistro** (`preregistro_E2.md`), prueba de humo y piloto de tiempo (`results/e2/prueba_humo/`).
- **Búsqueda de hiperparámetros:** 42 corridas, 14 modelos × 3 tasas (`results/e2/busqueda.csv`).
- **Corridas finales:** 70 de 70 (14 modelos × semillas 42–46), más la máscara vacía (`results/e2/corridas.csv`).
- **Análisis confirmatorio:** RQ1, RQ2 y RQ4, Friedman con Nemenyi y pares con Benjamini–Hochberg (capítulo 4).
- **Exploratorios** (capítulo 5):
  - RQ3, calibración completa, robustez, latencia, FLOPs, costo, tamaños de efecto, varianza, Pareto, errores compartidos e incertidumbre;
  - ablación, sanidad, auditoría de fuga, paper guía, interpretabilidad y análisis cualitativo;
  - amenazas a la validez.
- **Techo de desempeño y taxonomía de errores:** γ = 0,27 con el techo del E1, y 4720 errores de los tres mejores clasificados por reglas (capítulo 5.6).
- **Reproducibilidad:**
  - resumen estructurado;
  - checklist del Apéndice B;
  - prueba de entorno limpio;
  - fechado del preregistro (tag `e2-preregistro` del repositorio del E1).

## Pendiente

| Tema | Estado |
|---|---|
| Re-anotación independiente de una submuestra, para un techo de desempeño no optimista (§12.1) | No hecha: el equipo no tiene un segundo anotador. Se usa el techo del E1 y se declara optimista |
| Revisión manual de una muestra estratificada de errores (§12.3), para separar tornillos sin anotar de fondo real | No hecha. La taxonomía se asigna por reglas geométricas |
| Kappa de Cohen del cribado y de la extracción (§3.1) | No aplica: hubo un solo revisor. Se declara |
| Extracción desde el texto completo de los 64 estudios | No hecha: la extracción usa título y resumen |
| Dockerfile (opcional en el E2) | No hecho. El E3 sí lo tiene |
| Presentación oral | Se hace en la sustentación |

## Qué se sabe que limita las conclusiones

- Mask2Former tuvo una corrida inestable (semilla 46). Se reporta, no se excluye: el preregistro solo permite excluir por fallo técnico.
- Con δ = 0.20, heredado del E1 y fijado allí después de ver resultados, la regla de decisión llama «equivalentes» a modelos que son peores. Por eso las tablas muestran también la dirección y el IC de cada diferencia.
- Familia, marco de software y presupuesto de entrenamiento están mezclados en la comparación de familias (RQ2); la prueba no identifica la causa.
- Seis épocas para todos los modelos: YOLOv8, YOLO11, YOLO26 y Mask2Former siguen mejorando en la última época y se declaran subentrenados (sección 4.9).
