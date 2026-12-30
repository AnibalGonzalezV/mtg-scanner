# Guía Rápida: Captura y Etiquetado de ~100 Fotos Reales (Validación Fase 2)

El detector se entrena con imágenes sintéticas, pero **los criterios de aceptación de Fase 2 (`mAP@50 >= 96%`, `Recall >= 95%`, `Corner NME <= 2.5%`) se miden sobre fotos reales** tomadas con tu teléfono Android físico.

## 1. Desglose Recomendado (100 Fotos)

Usa resolución estándar de cámara (sin modo retrato/zoom digital excesivo) y desactiva el flash salvo en el subgrupo indicado:

| Cantidad | Escenario | Qué buscar |
| :---: | :--- | :--- |
| **35** | **Carpeta 3×3 con reflejos** | Luz de techo/ventana artificial generando brillo sobre los folios plásticos; incluir páginas llenas y parcialmente vacías (con y sin sleeves internos). |
| **25** | **Carpeta 3×3 en ángulo (20°–35°)** | Perspectiva inclinada lateral y superior (típica al sostener el teléfono en tienda). |
| **15** | **Cartas difíciles** | Cartas *Borderless / Full-Art*, *Retro Frame*, *Showcase*, *Foil*, cartas de borde blanco, y **1–2 cartas parcialmente cortadas** en el borde del encuadre. |
| **15** | **Mesa / Playmat** | 3–8 cartas sueltas sobre madera o playmat ilustrado, incluyendo rotaciones a 45°/90°/180° y leve solapamiento. |
| **10** | **Negativos duros (0 cartas)** | Carpeta vacía, playmat ilustrado muy detallado sin cartas, sleeves vacíos y cajas de mazo. |

## 2. Copiar desde el Teléfono al Disco `D:`

```powershell
# Crea la carpeta raw (ignorada por Git)
mkdir D:\dev\mtg-scanner\ml-training\datasets\real_val\raw

# Copia las fotos desde DCIM/Camera (o por cable USB)
adb pull /sdcard/DCIM/Camera/ D:\dev\mtg-scanner\ml-training\datasets\real_val\raw\
```

## 3. Etiquetado Rápido (4 clics por carta, ~15–20 min para 100 fotos)

```powershell
cd D:\dev\mtg-scanner\ml-training
.\.venv\Scripts\python.exe tools\annotate_real_photos.py `
  --images-dir datasets\real_val\raw `
  --out-dir datasets\real_val
```

**Orden obligatorio de clics en sentido horario (borde corto primero `0→1`):**
1. **`0:TL`** (esquina superior izquierda física de la carta)
2. **`1:TR`** (esquina superior derecha física de la carta)
3. **`2:BR`** (esquina inferior derecha)
4. **`3:BL`** (esquina inferior izquierda)

**Atajos de teclado:**
- `z`: deshace el último clic (o la última carta completa si no hay clics pendientes).
- `Enter` / `Espacio` / `n`: guarda y pasa a la siguiente foto (para negativos duros, pulsa `n` con 0 cartas).
- `s`: omite la foto sin guardar.
- `q`: guarda el progreso y sale (al re-ejecutar, reanuda automáticamente donde lo dejaste).

## 4. Evaluar Modelos contra tus Fotos Reales

```powershell
# Evaluar ONNX (local)
.\.venv\Scripts\python.exe -m detector.eval_detector `
  --data-dir datasets\real_val `
  --model outputs\export\detector_yolox_quad.onnx

# Evaluar LiteRT INT8 (Colab o local con ai-edge-litert)
.\.venv\Scripts\python.exe -m detector.eval_detector `
  --data-dir datasets\real_val `
  --model outputs\export\detector_yolox_quad_int8.tflite
```

> **Nota:** `datasets/real_val/` está excluido en `.gitignore` para no subir fotos personales ni binarios al repositorio.
