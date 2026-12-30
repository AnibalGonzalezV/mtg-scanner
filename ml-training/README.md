# `ml-training` (Fases 2 y 3)

Pipeline reproducible en **PyTorch moderno limpio (100% Apache 2.0 / MIT — sin `yolox` legacy ni `ultralytics` AGPL)**.

## Fase 2 — Detector Multi-Carta `YOLOX-Quad INT8`

- **Contrato de tensores para LiteRT / C++ (Fase 4):** ver [detector-contract.md](../docs/architecture/detector-contract.md)
  - Entrada: `images` `[1, 3, 512, 512]` RGB `/ 255.0` (NHWC en LiteRT), letterbox con padding `(114, 114, 114)`.
  - Salidas (sin NMS dinámico): `obj_scores` `[1, 5376, 1]` (`sigmoid`) y `box_quads` `[1, 5376, 12]` (`[cx, cy, w, h, x0..y3] / 512.0`).
  - Tamaño estimado en `INT8`: **`~3.2 MB`** (`3.15M` parámetros, `12.34 MB` FP32 ONNX).
- **Módulos:**
  - `synthetic_gen/download_scryfall_arts.py`: muestreo estratificado (retro, modern, 2015, borderless, showcase, white-border, DFC, split/adventure) con rate-limit `50–100 ms` y caché en `raw_images/`.
  - `synthetic_gen/binder_compositor.py` y `glare_augmentations.py`: carpetas 3×3 (costuras, lomo, sleeves internos/coloreados, reflejos especulares, sombras, perspectiva 3D), mesas/playmats (`0°–360°`, solapamiento `<= 18%`), negativos duros (carpetas vacías, playmats ilustrados sin cartas, sleeves vacíos) y regla de recorte en borde (`>= 45%` área visible y `>= 2` esquinas dentro).
  - `synthetic_gen/export_coco_quad.py`: exporta COCO-Quad + grilla visual numerada (`0:TL, 1:TR, 2:BR, 3:BL`).
  - `detector/model_yolox_quad.py`: `CSPDarknet` (stem stride-2 sin `Focus Slice`) o `MobileNetV3-Large` (`torchvision`) + `PAFPN` + `DecoupledQuadHead`.
  - `detector/losses.py`: BCE + CIoU + **`HalfTurnInvariantWingLoss`** (`min` entre `[0,1,2,3]` y `[2,3,0,1]` para evitar saltos cerca de 180°) + penalización de convexidad + regularizador débil MTG (`63/88`).
  - `detector/train.py`: `AdamW`, cosine LR + warmup, EMA, AMP en GPU, **reanudación automática desde `last.pt`**.
  - `detector/eval_detector.py`: evalúa `.pt`, `.onnx` y `.tflite` (`mAP@50`, `Recall`, `Precision`, `Corner NME`).
  - `detector/export_litert_int8.py`: exportación estática `PyTorch → ONNX` (con verificación de paridad) y `onnx2tf` → `INT8 .tflite` (con 500 imágenes de calibración en Colab/Linux).
- **Notebook Colab / Kaggle:** `notebooks/01_colab_train_detector.ipynb` (detección automática de entorno, Google Drive / Kaggle working dir, reanudación automática).
- **Captura y etiquetado de 100 fotos reales:** ver [REAL_PHOTO_CAPTURE_GUIDE.md](tools/REAL_PHOTO_CAPTURE_GUIDE.md) y `tools/annotate_real_photos.py`.

## Entorno Local Windows (Python 3.11 en `D:`)

```powershell
cd D:\dev\mtg-scanner\ml-training
.\.venv\Scripts\python.exe -m pytest -v

# Descargar 24 cartas estratificadas (caché en raw_images/)
.\.venv\Scripts\python.exe -m synthetic_gen.download_scryfall_arts `
  --bulk ..\data-pipeline\tmp\scryfall_default_cards.jsonl.gz `
  --out-dir raw_images --max-cards 24 --delay-ms 80

# Generar mini dataset + grilla de inspección visual
.\.venv\Scripts\python.exe -m synthetic_gen.export_coco_quad `
  --manifest raw_images\manifest_arts.json `
  --out-dir tmp\smoke_ds --train-count 18 --val-count 6 --calib-count 4 `
  --debug-dir tmp\debug_samples
```

## Fase 3 — Embedder Visual `MobileNetV3-Large 0.75x` + Índice `USearch`

- **Contrato binario y cuantización:** ver [embedder-contract.md](../docs/architecture/embedder-contract.md)
  - Entrada: `card_images` `[1, 3, 224, 160]` RGB `[0, 1]` (normalización ImageNet **embebida en el grafo**).
  - Salida: `embedding` `[1, 128]` L2-normalizado; cuantización simétrica `int8` con escala fija `127.0` (`[-127, 127]`).
  - `USearch==2.26.6`: `ndim=128`, `metric='cos'`, `dtype='i8'`, `connectivity=16`, claves `uint32 = (card_id << 1) | face_index`.
  - Tamaño estimado `INT8`: **`~1.9–2.3 MB`** (`1.82M` params, `6.93 MB` FP32 ONNX).
- **Módulos:**
  - `embedder/card_cache.py`: descarga directa desde CDN `cards.scryfall.io` usando URLs de `default_cards.jsonl.gz` (excluye `art_series`/tokens por defecto), redimensionado `192×268` JPEG q90 en shards `.tar` reanudables (**~1.5–1.8 GB** para todo el catálogo).
  - `embedder/model_mobilenetv3.py`, `metric_losses.py`, `augmentations.py`: `Sub-Center ArcFace + Multi-Similarity`, jitter de `2–4%` en las 4 esquinas antes del warp `160×224`, reflejos/sombras/blur/JPEG.
  - `embedder/train_embedder.py`: clases agrupadas por `(art_group_id, frame_version, border_color, frame_effects_hash, face_index)` con reanudación automática desde `last.pt`.
  - `embedder/export_embedder_int8.py`: `PyTorch → ONNX` opset 17 + `onnx2tf` → `INT8 .tflite`.
  - `embedder/build_catalog_index.py` y `build_delta_index.py`: índice base + `base_indexed_ids.bin` + delta semanal (`.github/workflows/weekly-catalog-delta.yml`).
  - `embedder/benchmark_real_photos.py`: cadena end-to-end `YOLOX-Quad ONNX → Warp 160×224 → MobileNetV3 ONNX → Dual USearch mmap (con fallback 180° si cos_sim < 0.62) → prices.sqlite`.
- **Notebooks:** `notebooks/02_kaggle_train_embedder.ipynb` y `notebooks/03_colab_build_full_index.ipynb`.

> Todos los datasets, imágenes descargadas, cachés, `.venv`, checkpoints y modelos exportados están excluidos en `.gitignore`.
