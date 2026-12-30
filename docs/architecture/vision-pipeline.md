# Diseño Técnico del Pipeline de Visión On-Device

## 1. Arquitectura en Dos Carriles (C++ / Nitro / VisionCamera)

Ningún frame completo (`1920×1080` YUV420 ≈ `3.1 MB`) cruza el puente JSI ni se copia al hilo de JavaScript.

```text
[Cámara YUV_420_888]
        │
        ▼
[Carril 1 — Hilo C++ Frame Processor (20–30 Hz, 10–16 ms)]
  1. Resize YUV -> RGB 512x512 (LibYUV / OpenCV NEON)
  2. LiteRT YOLOX-Quad INT8 -> N × [TL, TR, BR, BL, score]
  3. Validación geométrica (convexidad + aspect ratio MTG 0.7159 ∈ [0.58, 0.86])
  4. ByteTrack + suavizado EMA de 4 esquinas -> track_id estable
  5. Si track_id es NEW o requiere RETRY por mejor nitidez/menos reflejo:
       copiar ROI YUV mínima (~40–80 KB, object pool) -> RingBuffer (max 12 jobs)
  6. Leer TrackResultMap lock-free/fast-lock -> empaquetar estado (~1 KB)
        │
        ├──► (Asíncrono, no bloquea Carril 1)
        │    [Carril 2 — Hilo C++ Worker Dedicado (25–45 ms / carta nueva)]
        │      1. OpenCV (core+imgproc): YUV->RGB + cv::warpPerspective 160×224
        │      2. Métricas de calidad: varianza Laplaciano + ratio saturación especular
        │      3. LiteRT MobileNetV3-L0.75 INT8 (XNNPACK 2–4 threads) -> vector 128-d L2
        │      4. USearch mmap dual (Base + Delta) -> Top-K coseno (< 1.5 ms)
        │      5. Si similitud Top-1 < 0.62 -> reintentar con rotación 180° del warp
        │      6. Actualizar TrackResultMap (track_id -> card_id, conf, same_art_flag)
        │
        ▼
[Worklet + Skia GPU (60 FPS, cero re-renders React)]
  - LRU Price Cache + op-sqlite batch SELECT (< 0.5 ms solo para IDs nuevos)
  - Reanimated SharedValue -> Skia Canvas (polígonos, píldoras USD, tier color)
```

## 2. Política de Reintento Inteligente (*Best-Frame Re-ID*)

- `LOCKED`: similitud coseno `>= 0.75` y saturación especular `<= 18%`.
- `LOW_CONFIDENCE`: similitud `< 0.70` o saturación `> 18%`. Se permiten hasta 3 reintentos espaciados cada `350 ms` cuando entra un ROI con menor reflejo o mayor nitidez.
- `SCANNING`: polígono visible con borde gris mientras el Carril 2 procesa el job.

## 3. Presupuesto de Latencia (Android Gama Media `arm64-v8a`)

| Etapa | Hilo / Motor | Presupuesto |
| :--- | :--- | :--- |
| Resize `YUV -> 512×512` | Frame Processor C++ | 2–3 ms |
| `YOLOX-Quad INT8` | LiteRT (GPU o XNNPACK) | 8–15 ms |
| `ByteTrack` + EMA | Frame Processor C++ | < 0.5 ms |
| Warp OpenCV `160×224` | Worker C++ | 2–4 ms |
| `MobileNetV3 INT8` | Worker C++ (XNNPACK) | 4–7 ms |
| `USearch` (Base + Delta) | Worker C++ (`mmap` NEON) | 0.5–1.5 ms |
| Batch `op-sqlite` (9 IDs) | Worklet + Cache LRU | < 1 ms |
| Render Overlay AR | Skia GPU | 2–4 ms |

## 4. OpenCV Minimal y Presupuesto de Binario

- Enlazar únicamente `opencv_core` y `opencv_imgproc` (LTO/strip para `arm64-v8a`): ~2.5–3.5 MB en vez de 40+ MB.
- `reactNativeArchitectures=arm64-v8a` en desarrollo local; `buildStagingDirectory=D:\.cxx` en Windows para evitar `MAX_PATH`.

## 5. Código de Colores AR

| Rango Normal NM (USD) | Color | Hex |
| :--- | :--- | :--- |
| `< $1.00` | Gris neutro | `#6B7280` |
| `$1.00 – $4.99` | Blanco brillante | `#F9FAFB` |
| `$5.00 – $19.99` | Dorado | `#F59E0B` |
| `>= $20.00` | Morado mítico | `#A855F7` |
