# ADR-001: Detector Multi-Carta Apache 2.0 (`YOLOX-Quad`)

- **Estado:** Aprobado
- **Fecha:** 2026-12-30

## Contexto

Necesitamos detectar simultáneamente múltiples cartas de Magic: The Gathering (carpetas 3×3 dentro de folios plásticos con reflejos y cartas sueltas sobre mesas) y obtener las **4 esquinas** para aplicar *perspective warp* antes de extraer embeddings visuales. Debe ser 100% open-source con licencia permisiva (prohibido Ultralytics/YOLO11 por AGPL-3.0) y exportable a LiteRT `INT8`.

## Opciones Evaluadas

| Criterio | `YOLOX` (Tiny/S + Quad) | `RT-DETRv2` | `RF-DETR` (Nano/Small) |
| :--- | :--- | :--- | :--- |
| Licencia | Apache 2.0 | Apache 2.0 | Apache 2.0 |
| Exportación LiteRT `INT8` | Determinista y robusta (`onnx2tf`) | Compleja (atención deformable) | Limitada (sobre todo FP16/FP32) |
| Latencia Android gama media | 8–15 ms | 35–70 ms | 25–55 ms sin NPU QNN |

## Decisión

Adoptar **`YOLOX-Tiny` (baseline) / `YOLOX-S` (fallback de precisión)** extendido con una rama convolucional de regresión de **4 esquinas canónicas (`TL → TR → BR → BL`)** llamada `YOLOX-Quad`, entrenada con **Wing Loss / Smooth L1** más penalización de convexidad.

## Consecuencias

- Se descarta Canny/contornos clásicos porque fallan en reflejos de folios, bordes negros sobre hojas negras y cartas *Borderless/Full-Art*.
- En C++ se valida convexidad y relación de aspecto (`63/88 ≈ 0.7159`, tolerancia `[0.58, 0.86]`).
- Si en Carril 2 la similitud Top-1 `< 0.62`, se prueba una rotación de 180° del recorte warpeado.
