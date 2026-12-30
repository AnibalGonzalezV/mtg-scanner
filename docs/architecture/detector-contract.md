# Contrato de Tensores — Detector `YOLOX-Quad INT8` (LiteRT / C++ Fase 4)

Este documento fija el contrato exacto entre el entrenamiento (`ml-training/detector/`), la exportación `ONNX → LiteRT INT8` y el decodificador C++ en Fase 4 (`modules/mtg-vision-native/`).

## 1. Entrada del Modelo

| Propiedad | Valor |
| :--- | :--- |
| Nombre tensor | `images` |
| Layout ONNX / PyTorch | `NCHW` — `[1, 3, 512, 512]` |
| Layout LiteRT (`.tflite`) | `NHWC` — `[1, 512, 512, 3]` (transpuesto automáticamente por `onnx2tf`) |
| Espacio de color | **RGB** (no BGR) |
| Normalización | **`pixel / 255.0`** en `[0.0, 1.0]` (`FP32` antes de cuantización `INT8` de entrada) |
| Preprocesamiento | Letterbox **con padding gris `(114, 114, 114)`** preservando relación de aspecto (guardar `(scale, pad_x, pad_y)` para mapear esquinas de vuelta a coordenadas de cámara) |

## 2. Salida del Modelo (Sin NMS Dinámico, 100% Ops Estándar LiteRT `INT8`)

El grafo exportado **NO** contiene `NonMaxSuppression`, `TopK` dinámico ni bucles de control. Produce un único tensor denso estático:

- **Strides:** `[8, 16, 32]` sobre `512×512` → grillas `64×64` (`4096`), `32×32` (`1024`), `16×16` (`256`).
- **Total de anclas (`N_anchors`):** `4096 + 1024 + 256 = 5376`.
- **Layout ONNX / PyTorch:** `predictions` con shape **`[1, 5376, 13]`**.
- **Layout LiteRT (`.tflite`):** `predictions` con shape **`[1, 5376, 13]`** (estático).

### Canales por cada fila `a ∈ [0, 5375]` (en el espacio `512×512` ya decodificado o logits claros)

En el grafo exportado **decodificamos explícitamente `(cx, cy, w, h)` y las 4 esquinas `(x0, y0, ..., x3, y3)` en píxeles `[0..512]`** y emitimos **`obj_prob = sigmoid(obj_logit)`** directamente usando únicamente `Add`, `Mul`, `Exp`/`Sigmoid` estáticos (100% soportados en LiteRT `INT8`/XNNPACK/GPU):

| Índice | Campo | Rango / Unidades | Uso |
| :---: | :--- | :--- | :--- |
| `0` | `obj_prob` | `[0, 1]` | Probabilidad de que exista una carta MTG en esta ancla |
| `1..4` | `cx, cy, w, h` | píxeles en `[0, 512]` | Caja AABB para NMS rápido en C++ |
| `5..6` | `x0, y0` (`TL`) | píxeles en `[0, 512]` | Esquina 0 (borde corto `0→1`, sentido horario) |
| `7..8` | `x1, y1` (`TR`) | píxeles en `[0, 512]` | Esquina 1 |
| `9..10` | `x2, y2` (`BR`) | píxeles en `[0, 512]` | Esquina 2 |
| `11..12` | `x3, y3` (`BL`) | píxeles en `[0, 512]` | Esquina 3 |

> **Nota sobre cuantización `INT8`:** si durante el benchmark de calibración en Colab la escala compartida `obj_prob ∈ [0,1]` vs coordenadas `[0,512]` degradara precisión en `INT8`, el script de exportación soporta el flag `--output-mode normalized`, que divide `cx,cy,w,h,x0..y3` por `512.0` para que **los 13 canales compartan un rango homogéneo `~[0, 1]`** (ideal para cuantización afín por tensor `INT8`). Se deja **normalizado (`[0, 1]`)** o **en píxeles** documentado en `detector_metadata.json` junto al `.tflite`.
>
> **Decisión por defecto para exportación:** usar **`raw_heads` o `normalized`**, concretamente **salidas normalizadas `[0..1]` para los 13 canales (`--normalized-coords`)** al cuantizar a `INT8`, porque un único scale factor `q_scale ≈ 1/255` representa `obj_prob` con `~0.004` de resolución Y coordenadas `512×` con `~2 px` (o mejor aún: **dos tensores de salida** si la cabeza `obj` y `coords` se cuantizan independientemente → **precision sub-píxel y `obj_prob` intacto**!).
>
> **Contrato final adoptado (2 tensores estáticos para máxima fidelidad `INT8`):**
> - Tensor 0 `obj_scores`: shape `[1, 5376, 1]`, rango `[0, 1]` (`sigmoid(obj)`).
> - Tensor 1 `box_quads`: shape `[1, 5376, 12]`, `[cx, cy, w, h, x0, y0, x1, y1, x2, y2, x3, y3]` normalizados a `[0, 1]` (multiplicar por `512.0` al decodificar en C++; con `INT8` `scale ≈ 1.4/255` cubre márgenes fuera del encuadre `[-0.2, 1.2]` con resolución `< 2.8 px`, y en `FP16`/`int16` sub-píxel!).

## 3. Orden Canónico de las 4 Esquinas y Estabilidad ante Rotaciones

Las cartas físicas de Magic tienen proporción $63\text{ mm} \times 88\text{ mm} \approx 0.7159$:
1. Las 4 esquinas se etiquetan en **sentido horario** en el marco físico de la carta: `0:TL → 1:TR → 2:BR → 3:BL`, donde:
   - `0→1` y `2→3` son siempre los **lados cortos (`63 mm`)**.
   - `1→2` y `3→0` son siempre los **lados largos (`88 mm`)**.
2. **Estabilidad angular (`half_turn_invariant`):**
   - Al rotar suavemente una carta sobre una mesa cerca de `90°` o `270°`, el lado corto sigue siendo `0→1` sin ningún salto discontinuo en las etiquetas (a diferencia del ordenamiento geométrico `top-most`).
   - La única ambigüedad visual de silueta ocurre a **`180°`** (`0:TL` vs `2:BR`). Por ello, `WingLoss` en `losses.py` evalúa la **pérdida mínima entre la asignación directa `[0,1,2,3]` y la media vuelta `[2,3,0,1]`** (`min(L(pred, gt), L(pred, roll(gt, 2)))`).
   - En C++ (Fase 4), si tras aplicar `warpPerspective` la similitud coseno Top-1 del embedder cae por debajo de `0.62`, el Carril 2 evalúa automáticamente la rotación `180°` del recorte.

## 4. Regla de Visibilidad para Cartas Cortadas en los Bordes

Una carta sintética parcialmente fuera del encuadre solo se conserva como etiqueta positiva si cumple **simultáneamente**:
- Área visible dentro del canvas `>= 45%` del área original del polígono completo.
- Al menos `2` de sus `4` esquinas están estrictamente dentro del canvas `[0, 512]`.
- Sus coordenadas de esquina proyectadas permanecen dentro del rango representable `[-0.25, 1.25]` (evita inventar esquinas muy lejanas fuera de pantalla).
- Si no cumple estas reglas, se trata como región ignorada/contexto o se descarta en el compositor.
