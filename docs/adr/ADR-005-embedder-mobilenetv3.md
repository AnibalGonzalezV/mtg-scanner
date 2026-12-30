# ADR-005: Extractor de Embeddings (`MobileNetV3-Large 0.75x` + Metric Learning)

- **Estado:** Aprobado
- **Fecha:** 2026-12-30

## Contexto

Necesitamos un descriptor visual compacto (`~128-d`), cuantizable a `INT8`, licencia Apache 2.0/BSD, capaz de distinguir ~110.000 impresiones de Magic (incluyendo variantes *Borderless*, *Retro*, *Showcase* y *Secret Lair*) bajo reflejos de folios plásticos y errores leves de perspectiva en `< 10 ms` en CPU ARM64.

## Decisión

- Arquitectura: **`MobileNetV3-Large (width 0.75x)`** con cabeza `Linear(960 → 128)` + `L2Norm` (sin bias), cuantizada a `INT8` (~3.2 MB).
- Resolución de entrada: **`160 × 224 × 3` RGB** (aspect ratio `0.7143` vs proporción física MTG `63/88 = 0.7159`, distorsión `< 0.2%`, ~29% menos FLOPs que `224 × 224`).
- Entrenamiento: **Sub-Center ArcFace + Multi-Similarity Loss** agrupando clases por `(illustration_id, frame, border_color, frame_effects_hash)` para no colapsar el espacio métrico forzando a separar reimpresiones visualmente idénticas.

## Consecuencias

- Las reimpresiones de arte y marco idénticos se agrupan bajo `art_group_id` en el Bottom Sheet y se desempatan automáticamente con OCR de esquina inferior izquierda en Fase 5.
