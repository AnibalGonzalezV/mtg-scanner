# Plan Maestro de Ingeniería — MTG Multi-Card Real-Time Scanner

Este documento consolida la arquitectura de referencia, las decisiones técnicas (ADRs), los contratos de datos, el diseño del pipeline de visión on-device y la hoja de ruta verificable de las 5 fases, incorporando los ajustes de entorno Windows en `D:`, almacenamiento de `id_registry.tsv.gz` en GitHub Releases, `node:sqlite` nativo y manejo explícito de `qty_buying` en modo fallback MTGJSON.

## 1. Visión del Producto y Requisitos Funcionales

Aplicación móvil Android-first (arquitectura preparada para iOS) que escanea múltiples cartas de Magic: The Gathering en tiempo real (carpetas 3×3 en folios plásticos con reflejos o cartas sueltas en mesa) y muestra precios en USD de Card Kingdom con latencia `< 80 ms` por identificación nueva y 0 llamadas de red durante el escaneo.

### UX en Dos Niveles
- **Nivel 1 (AR en vivo, 60 FPS en GPU):** píldora compacta sobre cada carta con precio Normal NM USD y código de edición (ej. `$14.50 · MH3`), color por rango (`< $1` gris, `$1–$5` blanco, `$5–$20` dorado, `>= $20` morado), indicador `⇄` para reimpresiones de arte idéntico, sumatoria total en vivo y botón **Congelar Frame (Freeze Page)**.
- **Nivel 2 (Inspector Bottom Sheet):** `@gorhom/bottom-sheet` al tocar cualquier carta con toggle Normal/Foil/Etched, precios Buylist (mostrando ausencia cuando Card Kingdom no compra activamente), selector rápido **"¿Otra edición?"** agrupado por `art_group_id` y créditos de artista.

## 2. Resumen de ADRs

| ADR | Decisión |
| :--- | :--- |
| [ADR-001](../adr/ADR-001-detector-yolox-quad.md) | `YOLOX-Tiny`/`S` (Apache 2.0) con rama `Quad` de 4 esquinas canónicas (`TL→TR→BR→BL`). |
| [ADR-002](../adr/ADR-002-ml-runtime-litert.md) | `LiteRT` (`INT8`) enlazado en C++ vía Nitro Module (GPU/XNNPACK). |
| [ADR-003](../adr/ADR-003-vector-search-usearch.md) | `USearch` (Apache 2.0, header-only C++ HNSW `i8`, `mmap` dual `Base + Delta`). |
| [ADR-004](../adr/ADR-004-pricing-ck-hybrid.md) | Scryfall `default_cards` + Card Kingdom API v2 + fallback MTGJSON (`buylist_qty_verified` explícito). |
| [ADR-005](../adr/ADR-005-embedder-mobilenetv3.md) | `MobileNetV3-Large (0.75x)` `160×224` → `128-d` L2 con Sub-Center ArcFace + Multi-Similarity. |
| [ADR-006](../adr/ADR-006-asset-sync-delta.md) | 3 artefactos versionados (`prices.sqlite.gz`, `catalog_base.usearch.gz`, `catalog_delta.usearch.gz`) + `id_registry.tsv.gz` en **GitHub Releases** (nunca en Git). |
| [ADR-007](../adr/ADR-007-pipeline-sqlite-node-native.md) | `node:sqlite` (`DatabaseSync`) en `data-pipeline` (Node.js `>= 22.13`, recomendado Node 24 LTS) para eliminar `node-gyp` / VS Build Tools en Windows. |

## 3. Esquema SQLite Compacto (`prices.sqlite`) y Contrato `manifest.json`

Optimizado para minimizar la descarga diaria (`prices.sqlite.gz <= 8 MB`) y mantener consultas batch de 9 cartas `< 1 ms`:

- **Tablas:**
  - `meta` (`WITHOUT ROWID`): metadatos del snapshot (`schema_version`, `price_source`, `buylist_qty_verified`, `card_count`, `set_count`, `artist_count`, `art_group_count`, etc.).
  - `sets(id INTEGER PRIMARY KEY, code TEXT UNIQUE, name TEXT)`: catálogo normalizado de ediciones (~1,008 sets).
  - `artists(id INTEGER PRIMARY KEY, name TEXT UNIQUE)`: catálogo normalizado de artistas.
  - `cards`: clave primaria entera inmutable `id` (usada en USearch como `key = (id << 1) | face_index`), `scryfall_id BLOB(16)` (sin índice `UNIQUE` redundante en la BD móvil de solo lectura; la unicidad se garantiza en el pipeline y `id_registry.tsv.gz`), `oracle_id` y `art_group_id` mapeados a enteros compactos por snapshot, `set_id`, `artist_id`, flags de marco (`is_dfc`, `is_borderless`, `is_retro`, `is_showcase`), `default_finish` y precios en **centavos USD (`INTEGER`)**. Sin columna `ck_url_slug` (~42 bytes/fila ahorrados).
- **Índices esenciales (solo 2 en `cards`):**
  - `idx_cards_art_group(art_group_id, COALESCE(price_normal_cents, price_foil_cents, price_etched_cents, 0) DESC)` — selector rápido **"¿Otra edición?"**.
  - `idx_cards_set_collector(set_id, collector_number)` — desempate OCR de Fase 5.
  - Se omiten el índice `UNIQUE` sobre `scryfall_id` y `idx_cards_oracle` (no requeridos en el MVP móvil).
- **Regla `meta.buylist_qty_verified`:**
  - `'1'` cuando `price_source === 'cardkingdom_api_v2'` (`qty_buying <= 0` → `buylist_*_cents = NULL`).
  - `'0'` cuando `price_source === 'mtgjson_fallback'` (porque `AllPricesToday.json` no expone `qty_buying`).
- `id_registry.tsv.gz` se descarga de GitHub Releases (`data-latest`) al inicio de cada corrida y se vuelve a subir a `data-latest` y al release fechado `data-YYYY-MM-DD`. **Nunca se commitea al repositorio Git.**
- Reemplazo atómico en la app móvil mediante archivos inmutables por versión (`prices_<version>.sqlite`) + puntero atómico `active_db.json` + verificación `SHA-256` y `PRAGMA quick_check`.

## 4. Entorno Local Windows (Espacio en `C:` Limitado)

Todas las rutas pesadas de desarrollo y caché viven en `D:`:

| Recurso | Ruta Obligatoria / Recomendada |
| :--- | :--- |
| Raíz del repositorio | `D:\dev\mtg-scanner` |
| Android SDK / NDK / CMake | `ANDROID_HOME=D:\dev\android-sdk` (API 35, Build-Tools 35.0.0, NDK `27.3.13750724`, CMake `3.22.1`) |
| Caché de Gradle | `GRADLE_USER_HOME=D:\dev\.gradle` |
| Caché local de npm | `D:\dev\.npm-cache` (configurar localmente con `npm config set cache D:\dev\.npm-cache`, no hardcodear en `.npmrc` versionado) |
| CMake staging dir (Fase 4) | `buildStagingDirectory=D:\.cxx` |
| Windows Long Paths | `LongPathsEnabled = 1` y `git config --system core.longpaths true` |
| Node.js | `>= 22.13.0` (recomendado `24 LTS`) |
| JDK (Fase 4) | Eclipse Temurin JDK 17 LTS |
| Android NDK (Fase 4) | `r27c` / `r28c` alineado a Expo/RN elegido |
| Dispositivo de pruebas | Android físico `arm64-v8a` vía USB (`adb`), sin Emulator |

## 5. Hoja de Ruta en 5 Fases

1. **Fase 1 (`data-pipeline`):** Scryfall `default_cards` (`.jsonl.gz` streaming) + Card Kingdom API v2 / MTGJSON fallback → `prices.sqlite.gz`, `id_registry.tsv.gz`, `manifest.json`, suite de >= 50 cartas Golden reales, tests unitarios y workflows de GitHub Actions.
2. **Fase 2 (`ml-training/synthetic_gen` + `detector`):** generador sintético de carpetas 3×3 con reflejos y entrenamiento/exportación `YOLOX-Quad INT8` en Colab/Kaggle.
3. **Fase 3 (`ml-training/embedder`):** entrenamiento `MobileNetV3-L0.75` (`160×224`, `128-d`), generación de `catalog_base.usearch` (~114k vectores incl. DFC) y `catalog_delta.usearch`, benchmark end-to-end con fotos reales.
4. **Fase 4 (`mobile-app` núcleo nativo):** Expo CNG, VisionCamera, Nitro C++ (`LiteRT` + `OpenCV core/imgproc` + `ByteTrack` + `USearch mmap`), `op-sqlite`, Skia AR overlay, perfilado real en Android físico.
5. **Fase 5 (UX de tienda y sincronización):** Freeze Frame, Bottom Sheet (Foil/Etched/Buylist/Reimpresiones `art_group_id`), `AtomicUpdater`, OCR local opcional (ML Kit / Apple Vision) en esquina inferior izquierda.

## 6. Criterios de Aceptación Globales

- **Fase 1:** cobertura retail CK `>= 94%` en cartas `paper` jugables; `100%` Golden Cards aprobadas; `prices.sqlite.gz <= 8 MB`; consulta batch de 9 cartas `< 1 ms` mediana; workflow `< 5 min`.
- **Fase 2:** `mAP@50 >= 96%`, recall `>= 95%`, Corner NME `<= 2.5%` en fotos reales; `.tflite INT8 <= 6 MB`.
- **Fase 3:** Top-1 `>= 94%`, Top-3 `>= 98%` en fotos reales; búsqueda `USearch <= 2 ms` en ARM64; embedder `<= 4 MB`, `catalog_base.usearch.gz <= 22 MB`.
- **Fase 4:** UI AR `>= 50–60 FPS`; Carril 1 `<= 20 ms`; identificación nueva `<= 80 ms`; RAM RSS `<= 220 MB`.
- **Fase 5:** Bottom Sheet `< 100 ms`; recálculo `< 16 ms`; swap atómico resistente a kill de proceso; desempate OCR `>= 85%` en marco `2015+`.
