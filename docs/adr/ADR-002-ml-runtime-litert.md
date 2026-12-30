# ADR-002: Runtime ML On-Device (`LiteRT` en C++)

- **Estado:** Aprobado
- **Fecha:** 2026-12-30

## Contexto

El escáner debe ejecutar dos modelos `INT8` (`YOLOX-Quad` en Carril 1 y `MobileNetV3` en Carril 2) en Android gama media sin copias intermedias a JavaScript y con tamaño de binario acotado.

## Opciones Evaluadas

- **`LiteRT` (`react-native-fast-tflite` / C++ API):** Apache 2.0, ~3–5 MB (`arm64-v8a`), delegados XNNPACK NEON muy estables + GPU Delegate.
- **`react-native-executorch`:** BSD-3-Clause, ~12–25 MB según backends, excelente en Vulkan/QNN pero mayor fragmentación en GPUs Mali/PowerVR gama media y mayor complejidad para encadenar OpenCV → Embedder → USearch dentro del mismo módulo C++.

## Decisión

Utilizar **LiteRT (`INT8`)** invocado directamente desde nuestro módulo nativo C++ (Nitro Module) detrás de una interfaz abstracta `ICardInferenceEngine`:
- Carril 1 (`YOLOX-Quad`): GPU Delegate con fallback a XNNPACK 4 threads (benchmark real en Fase 4).
- Carril 2 (`MobileNetV3`): XNNPACK `INT8` (2–4 threads) en hilo worker dedicado para no competir con Skia a 60 FPS.

## Consecuencias

- Cero copias entre OpenCV warp → Embedder → USearch.
- La interfaz `ICardInferenceEngine` permite migrar a `ExecuTorch` (`.pte`) a futuro sin reescribir tracking, warp ni UI.
