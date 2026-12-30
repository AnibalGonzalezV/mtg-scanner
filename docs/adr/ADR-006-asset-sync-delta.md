# ADR-006: Sincronización Incremental y Registro `id_registry.tsv.gz` en GitHub Releases

- **Estado:** Aprobado (actualizado: `id_registry.tsv.gz` fuera del historial de Git)
- **Fecha:** 2026-12-30

## Contexto

Cada 6–8 semanas salen sets nuevos de Magic (~300–600 cartas). Re-descargar ~20 MB de índice vectorial diariamente es ineficiente, y commitear artefactos binarios al historial de Git inflaría el repositorio permanentemente.

## Decisión

1. **Tres artefactos versionados:**
   - `prices.sqlite.gz` (~5–7 MB): actualizado diariamente vía GitHub Actions.
   - `catalog_base.usearch.gz` (~18–21 MB): snapshot base (descarga inicial única o Play Asset Delivery en producción).
   - `catalog_delta.usearch.gz` (< 0.5–2 MB): vectores de cartas nuevas añadidas después de `cutoff_date` (workflow semanal).
2. **`id_registry.tsv.gz` (inmutabilidad de `cards.id`):**
   - Mapeo append-only `id\tscryfall_id` que garantiza que los enteros `cards.id` referenciados por `USearch` (`key = (id << 1) | face_index`) **nunca cambien** entre reconstrucciones diarias de `prices.sqlite`.
   - **Prohibido commitear `id_registry.tsv.gz` al historial de Git.** Está incluido en `.gitignore`.
   - Se almacena y versiona exclusivamente como artefacto en **GitHub Releases**:
     - Release rolling **`data-latest`** (fuente activa que descarga el workflow al iniciar).
     - Respaldo histórico en releases fechados **`data-YYYY-MM-DD`**.
   - Al inicio de cada corrida diaria, el workflow descarga `id_registry.tsv.gz` desde `data-latest`, asigna IDs monotónicos solo a los `scryfall_id` nuevos y vuelve a publicar la versión actualizada en `data-latest` y `data-YYYY-MM-DD`.
3. **Abstracción de CDN (`$0`):** `ReleaseProvider` apunta a GitHub Releases por defecto y está abstraído para migrar a **Cloudflare R2** sin cambios en el pipeline.
4. **Reemplazo atómico en móvil:** archivos inmutables por versión (`prices_<version>.sqlite`) + puntero `active_db.json` escrito con `tmp → fsync → rename` tras verificar `SHA-256` y `PRAGMA quick_check`.

## Consecuencias

- Historial Git completamente limpio (0 binarios acumulados).
- Respaldo histórico auditable y recuperación ante fallos desde releases fechados.
- Actualizaciones diarias móviles ligeras y seguras ante interrupciones.
