# `mobile-app` (Fases 4 y 5)

Este directorio alojará en las Fases 4 y 5 la aplicación móvil construida con:

- **Expo CNG / Prebuild** + TypeScript estricto (prohibido Expo Go y `expo-camera`).
- **`react-native-vision-camera`** + Worklets (Frame Processors JSI/C++).
- **`modules/mtg-vision-native/`**: módulo nativo C++ (Nitro Modules + OpenCV `core`/`imgproc` + LiteRT C API + ByteTrack + USearch `mmap`).
- **`@shopify/react-native-skia`** + `react-native-reanimated` (overlay AR en GPU a 60 FPS).
- **`@op-engineering/op-sqlite`** (lecturas locales `< 1 ms` + swap atómico de `prices.sqlite`).
- **`@gorhom/bottom-sheet`** (inspector Normal/Foil/Etched, Buylist y reimpresiones por `art_group_id`).

### Configuración Crítica en Windows (Espacio en `C:` Limitado)

- `ANDROID_HOME=D:\Android\Sdk`
- `GRADLE_USER_HOME=D:\dev\.gradle`
- `externalNativeBuild.cmake.buildStagingDirectory = file("D:/.cxx")`
- `reactNativeArchitectures=arm64-v8a` durante pruebas locales por USB (`adb`).
