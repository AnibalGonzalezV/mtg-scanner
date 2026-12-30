# ADR-007: `node:sqlite` Nativo en `data-pipeline` (Sin `node-gyp` en Windows)

- **Estado:** Aprobado
- **Fecha:** 2026-12-30

## Contexto

El `data-pipeline` de Fase 1 se implementa en TypeScript (Node.js) para compartir contratos de tipos con la app móvil. En Windows, paquetes SQLite con addons nativos como `better-sqlite3` pueden requerir compilación local con `node-gyp` y Visual Studio Build Tools si no hay prebuild exacto para la versión de Node instalada.

## Opciones Evaluadas

- **`better-sqlite3`:** muy maduro y rápido, pero depende de prebuilds por ABI y en Windows puede exigir Visual Studio Build Tools / Python para compilar desde fuente.
- **`node:sqlite` (`DatabaseSync`):** integrado en la librería estándar de Node.js (`>= 22.13.0` sin flags; verificado operativo en `v24.15.0` en este entorno). Cero dependencias externas, cero `node-gyp`, cero compilación nativa en Windows ni en Linux CI.

## Decisión

Utilizar **`node:sqlite` (`DatabaseSync`)** en `data-pipeline` (tanto en `sqlite-builder.ts` como en `validator.ts` y tests).
- Declarar `"engines": { "node": ">=22.13.0" }`.
- Usar Node.js `24` LTS en los workflows de GitHub Actions (`actions/setup-node@v4`).

## Consecuencias

- `npm install` en `data-pipeline` solo descarga paquetes JS puros (`zod`, `typescript`, `tsx`, `vitest`, `@types/node`), instalando en segundos en Windows sin Visual Studio Build Tools.
- Cero riesgo de desalineación de ABI al actualizar Node.js LTS.
- La app móvil (`mobile-app/`) sigue utilizando **`@op-engineering/op-sqlite`** (C++/JSI), que no tiene relación con la librería de generación offline.

## Optimización de Tamaño del Esquema Móvil (Ajuste de Cierre Fase 1)

En la primera corrida real (`111,154` cartas paper), guardar 3 UUIDs como texto de 36 bytes, repetir `set_name`/`artist`, mantener `ck_url_slug` (~42 bytes/fila) e índices B-Tree sobre UUIDs produjo `prices.sqlite` de `45.09 MB` raw (`17.98 MB` `.gz`). Para reducir el payload diario móvil:
- Tablas normalizadas `sets(id, code, name)` y `artists(id, name)` referenciadas por `INTEGER`.
- `art_group_id` y `oracle_id` mapeados a enteros compactos (`INTEGER`) por snapshot.
- `scryfall_id` almacenado como `BLOB(16)` sin índice `UNIQUE` redundante (unicidad garantizada en memoria por el pipeline e `id_registry.tsv.gz`).
- Eliminación de `ck_url_slug` e `idx_cards_oracle` (solo se conservan `idx_cards_art_group` e `idx_cards_set_collector`).
