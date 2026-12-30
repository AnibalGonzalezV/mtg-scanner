# `mobile-app` (Fase 4 — Núcleo Nativo Android)

Aplicación móvil **local-first** (Android `arm64-v8a` first, arquitectura lista para iOS) construida con **Expo SDK 54 (CNG / Prebuild)** + **React Native `0.81.5` (New Architecture)**.

## Matriz de Versiones Verificada

- `expo`: `54.0.38` | `react`: `19.1.0` | `react-native`: `0.81.5`
- `react-native-vision-camera`: `4.7.3` + `react-native-worklets-core`: `1.6.3`
- `@shopify/react-native-skia`: `2.2.12`
- `react-native-reanimated`: `~4.1.1` + `react-native-worklets`: `0.5.1`
- `react-native-nitro-modules`: `0.31.10` (pinned en `overrides`)
- `@op-engineering/op-sqlite`: `15.1.14`
- `expo-build-properties`: `~1.0.10` (`compileSdk=35`, `targetSdk=35`, `buildTools=35.0.0`, `ndk=27.3.13750724`)

## Dependencias C++ Precompiladas (`modules/mtg-vision-native/third_party/`, ignoradas en Git)

- **OpenCV `4.11.0` (Apache 2.0):** solo `libopencv_core.a` + `libopencv_imgproc.a` enlazadas estáticamente (`--gc-sections`). **Cero** compilación desde fuente.
- **LiteRT `1.4.0` C API (Apache 2.0):** `libtensorflowlite_jni.so` (`4.12 MB`).
- **USearch `v2.26.6` (Apache 2.0):** header-only con paridad binaria exacta contra Python `usearch==2.26.6` (`ndim=128`, `metric=cos`, `dtype=i8`, `connectivity=16`, escala `127.0`).
- Resultado real en `app-debug.apk` (`arm64-v8a`): **`libmtgvision.so` = `4.61 MB`**, APK debug total **`76.65 MB`**.

## Configuración Crítica en Windows (`D:`)

- `ANDROID_HOME=D:\dev\android-sdk`
- `GRADLE_USER_HOME=D:\dev\.gradle`
- Caché npm local: `D:\dev\.npm-cache`
- CMake staging: `buildStagingDirectory = file("D:/.cxx")` (app) y `file("D:/.cxx-mtgvision")` (módulo nativo)
- `reactNativeArchitectures=arm64-v8a` (`ndkVersion = "27.3.13750724"`)

## Comandos Útiles

```powershell
# Typecheck + Prebuild
cd D:\dev\mtg-scanner\mobile-app
npm run typecheck
npx expo prebuild --platform android --no-install

# Compilar APK Debug (arm64-v8a)
cd android
$env:ANDROID_HOME='D:\dev\android-sdk'
$env:GRADLE_USER_HOME='D:\dev\.gradle'
.\gradlew.bat :app:assembleDebug --no-daemon -PreactNativeArchitectures=arm64-v8a

# Instalar + copiar prices.sqlite real, modelos INT8 e índices USearch al dispositivo
D:\dev\android-sdk\platform-tools\adb.exe install -r app\build\outputs\apk\debug\app-debug.apk
D:\dev\android-sdk\platform-tools\adb.exe shell pm grant com.mtgscanner.app android.permission.CAMERA
..\scripts\push-dev-assets.ps1
```
