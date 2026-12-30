# Contrato de Tensores y Cuantización — Embedder `MobileNetV3-Large 0.75x` + `USearch`

Este documento fija el contrato exacto entre el entrenamiento (`ml-training/embedder/`), la generación de índices (`catalog_base.usearch` / `catalog_delta.usearch`) y el módulo C++ de Fase 4 (`modules/mtg-vision-native/`).

## 1. Entrada y Normalización Embebida en el Grafo

| Propiedad | Valor |
| :--- | :--- |
| Nombre tensor | `card_images` |
| Layout ONNX / PyTorch | `NCHW` — **`[1, 3, 224, 160]`** (`H=224, W=160`) |
| Layout LiteRT (`.tflite`) | `NHWC` — **`[1, 224, 160, 3]`** (proporción `160/224 = 0.7143` vs `63/88 = 0.7159`) |
| Espacio de color | **RGB** (no BGR) |
| Rango de entrada | **`[0.0, 1.0]`** (`pixel / 255.0` en FP32 antes de cuantización `INT8` de entrada) |
| Normalización ImageNet | **EMBEBIDA DENTRO DEL GRAFO** (`(x - mean) / std` con `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`). C++ **NO** realiza resta de media ni división por std en bucles manuales. |

## 2. Salida del Modelo (`128-d` L2-normalizado)

| Propiedad | Valor |
| :--- | :--- |
| Nombre tensor | `embedding` |
| Shape | `[1, 128]` |
| Propiedad matemática | Vector unitario **L2-normalizado**: `||e||₂ = 1.0` (con `eps = 1e-12` para estabilidad numérica) |
| Backends objetivo | LiteRT `INT8` (XNNPACK 2–4 threads en hilo worker Carril 2, Android `arm64-v8a`) |
| Tamaño estimado `.tflite` `INT8` | **`~3.0–3.6 MB`** |

## 3. Cuantización Exacta `float32 → int8` para `USearch` (Paridad Python ↔ C++)

Ambos extremos (**Python al indexar/evaluar** y **C++ en Android al consultar**) deben aplicar exactamente la misma cuantización simétrica sobre el vector L2-normalizado `e ∈ [-1.0, 1.0]`:

- **Factor de escala fijo:** **`EMBEDDING_I8_SCALE = 127.0`**
- **Fórmula exacta:**
  - Python: `np.clip(np.rint(e * 127.0), -127, 127).astype(np.int8)`
  - C++: `static_cast<int8_t>(std::clamp(std::nearbyint(e[i] * 127.0f), -127.0f, 127.0f))`
- *Nota de rango:* `[-127, 127]` (simétrico alrededor de `0`, nunca `-128`) garantiza invarianza exacta del signo y evita asimetría en el producto punto `i8` de `SimSIMD`/NEON.

> **Nota sobre similitud coseno en `USearch`:** `MetricKind.Cos` devuelve **distancia coseno** `d = 1 - cos_sim(u, v) ∈ [0, 2]`.
> Por lo tanto: **`cos_sim = 1.0 - distance`**.
> - Fallback de rotación `180°` en Carril 2: se dispara cuando **`cos_sim < 0.62`** (equivale a `distance > 0.38`).
> - Estado `LOCKED`: **`cos_sim >= 0.75`** (`distance <= 0.25`) y saturación especular `<= 18%`.

## 4. Contrato Binario `USearch` (Python `x86_64` ↔ C++ Android `arm64-v8a`)

| Parámetro | Valor Fijo |
| :--- | :--- |
| Versión fijada (`usearch`) | **`2.26.6`** (fijar la misma tag `v2.26.6` en headers C++ de Fase 4) |
| `ndim` | **`128`** |
| `metric` | **`cos`** (`MetricKind.Cos`) |
| `dtype` | **`i8`** (`ScalarKind.I8`) |
| `connectivity` (`M`) | **`16`** |
| `expansion_add` | **`128`** |
| `expansion_search` | **`64`** |
| Tipo de clave | **`uint32`** empaquetada como **`key = (card_id << 1) | face_index`** |
| `face_index` | `0` = frente de la carta; `1` = reverso (solo para cartas con `is_dfc = 1`) |
| Decodificación en C++ | `card_id = key >> 1`, `face_index = key & 1` |
| Carga en móvil | Zero-copy `mmap` (`index.view(path)`), búsqueda dual sobre `catalog_base.usearch` + `catalog_delta.usearch` |

## 5. Artefacto de Control de Delta (`base_indexed_ids.bin`)

Junto a `catalog_base.usearch.gz`, `build_catalog_index.py` emite `base_indexed_ids.bin` (array ordenado de `uint32` little-endian con cada `key = (card_id << 1) | face_index` ya indexada en la base; `~450 KB` para 115k claves).
El workflow semanal `.github/workflows/weekly-catalog-delta.yml` compara las cartas actuales en `prices.sqlite` / `default_cards.jsonl.gz` contra `base_indexed_ids.bin` y `base_cutoff_date` para indexar **únicamente las cartas nuevas** en `catalog_delta.usearch.gz`.
