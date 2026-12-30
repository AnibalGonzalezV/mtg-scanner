# MTG Multi-Card Real-Time Scanner

Aplicación móvil local-first (Android-first, arquitectura lista para iOS) para escanear simultáneamente múltiples cartas de Magic: The Gathering en tiempo real (páginas de carpeta 3×3 dentro de folios plásticos con reflejos o cartas sueltas sobre mesa) y mostrar su valor en USD según Card Kingdom.

## Restricciones de Diseño

- **Costo operativo:** `$0` (GitHub Actions + GitHub Releases, migrable a Cloudflare R2; entrenamiento en Google Colab / Kaggle).
- **Licencias:** 100% open-source permisivas (`MIT`, `Apache 2.0`, `BSD`). Sin AGPL/GPL (prohibido Ultralytics/YOLO11).
- **Latencia objetivo:** `< 80 ms` por identificación de carta nueva; UI/AR estable a 30–60 FPS sin ninguna llamada de red durante el escaneo.
- **Compilación local Windows:** Expo CNG / Prebuild (prohibido Expo Go y `expo-camera`).

## Arquitectura en Dos Carriles

1. **Carril Rápido (20–30 Hz C++, overlay Skia 60 FPS):** `YOLOX-Quad INT8` (Apache 2.0) detecta cajas y 4 esquinas canónicas (`TL → TR → BR → BL`). `ByteTrack` asigna IDs estables para no re-identificar cartas ya trackeadas.
2. **Carril de Identificación (1 vez por `track_id` nuevo):** recorte + *perspective warp* `160×224` en OpenCV C++ → `MobileNetV3-L0.75 INT8` (`128-d` L2) → `USearch` HNSW `mmap` (`Base + Delta`) → `op-sqlite` local.

## Estructura del Monorepo

```text
mtg-scanner/
├── .github/workflows/      # CI/CD diario de precios y checks
├── docs/
│   ├── architecture/       # Plan Maestro, pipeline de visión y cumplimiento WotC
│   └── adr/                # Architectural Decision Records (ADR-001 .. ADR-007)
├── data-pipeline/          # Fase 1: TypeScript (Node.js >= 22.13, node:sqlite)
├── ml-training/            # Fases 2–3: Dataset sintético, YOLOX-Quad, MobileNetV3, USearch
└── mobile-app/             # Fases 4–5: Expo CNG + VisionCamera + Nitro C++ + Skia
```

## Entorno Local en Windows (Rutas en `D:`)

Para proteger el espacio en `C:` y prevenir errores `MAX_PATH` con Gradle/CMake/NDK:

- Proyecto: `D:\dev\mtg-scanner`
- `ANDROID_HOME=D:\dev\android-sdk`
- `GRADLE_USER_HOME=D:\dev\.gradle`
- Caché npm local: `D:\dev\.npm-cache` (`npm config set cache D:\dev\.npm-cache`)
- CMake staging (Fase 4): `buildStagingDirectory=D:\.cxx`

## Inicio Rápido — Fase 1 (`data-pipeline`)

Requiere Node.js `>= 22.13.0` (recomendado Node 24 LTS; incluye `node:sqlite` nativo sin necesidad de Visual Studio Build Tools ni `node-gyp`).

```powershell
cd D:\dev\mtg-scanner\data-pipeline
npm install --cache D:\dev\.npm-cache
npm run typecheck
npm test
npm run pipeline:cached
```

Salida generada en `data-pipeline/dist/` (excluida de Git):
- `prices.sqlite` / `prices.sqlite.gz`
- `id_registry.tsv.gz` (versionado en GitHub Releases `data-latest` y `data-YYYY-MM-DD`, nunca en Git)
- `manifest.json`

## Aviso Legal (Wizards of the Coast Fan Content Policy)

Este proyecto es contenido de fans no oficial permitido bajo la Fan Content Policy de Wizards of the Coast. No está aprobado ni respaldado por Wizards. Partes de los materiales utilizados son propiedad de Wizards of the Coast. © Wizards of the Coast LLC.

Datos de cartas e imágenes provistos por Scryfall; precios referenciales en USD provistos por Card Kingdom API v2 y MTGJSON. El escaneo y acceso a datos base permanecen 100% gratuitos y preservan los créditos de artistas.
