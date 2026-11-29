# Hoja de extracción y valoración de calidad

Este capítulo cubre §3.1 del enunciado: la extracción estructurada y la valoración de la calidad metodológica de los **64 estudios incluidos** en la capa A (el problema).

- **Script:** `literatura/e2/extraccion_e2.py`.
- **Tabla, una fila por estudio:** [`extraccion_E2.csv`](../literatura/e2/extraccion_E2.csv).
- **Conteos:** `extraccion_resumen_E2.json`.

## Método

- **Fuente:** título y resumen de cada registro (`registros_unicos_E2.csv`). No se leyó el texto completo de los 64.
  - Un 0 significa "no se declara en el resumen", no "no existe en el paper".
- **Campos fijos:**
  - arquitecturas comparadas;
  - dataset público o propio;
  - objetos pequeños;
  - métricas;
  - partición;
  - repeticiones (semillas o corridas);
  - prueba estadística, y si esa prueba compara modelos;
  - código público.
- **Reglas:** expresiones regulares fijadas antes de contar; están en el script.
- **Revisión humana:** las marcas de repeticiones y de prueba estadística, que son las que sostienen el gap, se revisaron leyendo el resumen completo. Hubo dos correcciones, anotadas en la columna `nota_revision`:
  - **R0024:** "seed selection" es elegir una semilla, no repetir corridas.
  - **R0019:** su prueba compara subgrupos de pacientes, no modelos.
- **Calidad metodológica:** tres riesgos, cada uno con valor 1 si no se declara en el resumen:
  - **fuga:** partición no descrita;
  - **repeticiones:** una sola corrida o no declarado;
  - **inferencia:** sin prueba entre modelos.

  El riesgo total va de 0 a 3.
- **Un revisor**, sin kappa de Cohen: la misma limitación del cribado (capítulo 2).

## Resultados

| Campo | Estudios | % de 64 |
|---|---|---|
| Reportan alguna métrica en el resumen | 52 | 81,2 |
| Objetos pequeños o diminutos | 10 | 15,6 |
| Dataset propio | 10 | 15,6 |
| Dataset público con nombre | 7 | 10,9 |
| Describen la partición | 7 | 10,9 |
| Código público | 3 | 4,7 |
| Alguna prueba estadística | 2 | 3,1 |
| Prueba estadística **entre modelos** | 1 | 1,6 |
| Varias corridas o semillas | 0 | 0,0 |

- **Arquitecturas por estudio:** mediana de 2. La regla R4 del cribado exigía al menos 2.
- **Riesgo metodológico total:**
  - 57 estudios tienen riesgo 3, porque no declaran ni partición, ni repeticiones, ni prueba entre modelos;
  - 6 tienen riesgo 2;
  - 1 tiene riesgo 1 (R0024).
  - Ninguno tiene riesgo 0.
- **Ningún estudio** sobre objetos pequeños reporta una prueba estadística entre modelos.

## Lectura

- La literatura del problema compara, en la mediana, dos arquitecturas, con una sola corrida y sin inferencia.
- Es el mismo sesgo de reporte que tienen los diez papers del Top 10 (capítulo 2.2).
- De ahí sale el gap formulado en §3.4: ningún estudio compara muchas arquitecturas sobre objetos de ~10 px con partición por escena, varias semillas y corrección por comparaciones múltiples.
- Como la extracción es desde el resumen, el gap se formula como refutable: si un paper declara semillas solo en el texto completo, basta actualizar su fila.

**Estudio más cercano.** R0024 (Computers 2026, DOI 10.3390/computers15070449) segmenta residuos de metal y vidrio con YOLO. Tiene:
- protocolo de test bloqueado;
- validación consciente de la fuga;
- IC bootstrap por imagen.

Pero no cumple el gap porque:
- usa una sola corrida;
- trabaja con objetos no diminutos;
- su unidad es la imagen, no la escena.
