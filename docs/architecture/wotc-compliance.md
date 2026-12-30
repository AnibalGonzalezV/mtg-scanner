# Cumplimiento Legal y Licencias Open-Source

## 1. Wizards of the Coast Fan Content Policy

Requisitos obligatorios para el producto:

1. **Gratuito:** el escaneo de cartas, el acceso a metadatos de Scryfall, las imágenes/miniaturas de referencia y los precios base deben permanecer 100% gratuitos (sin paywalls sobre propiedad intelectual de WotC/Scryfall).
2. **Atribución de artistas:** la base de datos `prices.sqlite` preserva `artist` para cada impresión y la UI del inspector (`Bottom Sheet`) debe mostrarlo visiblemente.
3. **Aviso legal obligatorio en la app:**
   > "MTG Scanner is unofficial Fan Content permitted under the Fan Content Policy. Not approved/endorsed by Wizards. Portions of the materials used are property of Wizards of the Coast. © Wizards of the Coast LLC."
4. **Atribución de datos externos:** acreditar a Scryfall (API/Bulk Data), Card Kingdom (API v2 pricelist) y MTGJSON (fallback/identificadores).

## 2. Inventario de Licencias Permitidas

Solo se admiten dependencias con licencias comercialmente permisivas (`MIT`, `Apache 2.0`, `BSD`, `ISC`). **Prohibido** cualquier componente `AGPL`/`GPL` (en particular **Ultralytics / YOLO11**).

| Componente | Licencia | Rol |
| :--- | :--- | :--- |
| `YOLOX` | Apache 2.0 | Detector multi-carta + head `Quad` |
| `MobileNetV3` | Apache 2.0 / BSD | Extractor de embeddings `128-d` |
| `LiteRT` (Google AI Edge) | Apache 2.0 | Runtime ML on-device |
| `OpenCV` (`core` + `imgproc`) | Apache 2.0 | Preprocesamiento y *perspective warp* |
| `USearch` | Apache 2.0 | Índice HNSW `INT8` local con `mmap` |
| `React Native` / `Expo` | MIT | Framework móvil (CNG / Prebuild) |
| `react-native-vision-camera` | MIT | Cámara y Frame Processors |
| `react-native-nitro-modules` | MIT | Puente C++ zero-copy |
| `@shopify/react-native-skia` | MIT | Overlay AR en GPU |
| `react-native-reanimated` | MIT | Animaciones / `SharedValue` |
| `@op-engineering/op-sqlite` | MIT | SQLite C++/JSI en dispositivo |
| `@gorhom/bottom-sheet` | MIT | Inspector nivel 2 |
| `zod` | MIT | Validación de esquemas en `data-pipeline` |
| `typescript` | Apache 2.0 | Lenguaje de pipeline y app |
| `vitest` / `tsx` | MIT | Testing y ejecución TypeScript |
| `node:sqlite` (Node.js runtime) | MIT | Generación de `prices.sqlite` sin `node-gyp` |
