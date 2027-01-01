cmake_minimum_required(VERSION 3.22.1)
project(mtgvision LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Force -O3 optimization even in Debug builds so YUV/INT8 pixel loops & USearch never run at -O0
string(REPLACE "-O0" "-O3" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -O3 -DNDEBUG")

set(THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party")

# --- Prebuilt OpenCV 4.11.0 (static core + imgproc only, Apache 2.0) ---
set(OPENCV_INCLUDE_DIR "${THIRD_PARTY_DIR}/opencv/include")
set(OPENCV_LIB_DIR "${THIRD_PARTY_DIR}/opencv/lib/${ANDROID_ABI}")

add_library(opencv_core STATIC IMPORTED)
set_target_properties(opencv_core PROPERTIES IMPORTED_LOCATION "${OPENCV_LIB_DIR}/libopencv_core.a")

add_library(opencv_imgproc STATIC IMPORTED)
set_target_properties(opencv_imgproc PROPERTIES IMPORTED_LOCATION "${OPENCV_LIB_DIR}/libopencv_imgproc.a")

add_library(opencv_tegra_hal STATIC IMPORTED)
set_target_properties(opencv_tegra_hal PROPERTIES IMPORTED_LOCATION "${OPENCV_LIB_DIR}/libtegra_hal.a")

add_library(opencv_kleidicv STATIC IMPORTED)
set_target_properties(opencv_kleidicv PROPERTIES IMPORTED_LOCATION "${OPENCV_LIB_DIR}/libkleidicv.a")

add_library(opencv_kleidicv_thread STATIC IMPORTED)
set_target_properties(opencv_kleidicv_thread PROPERTIES IMPORTED_LOCATION "${OPENCV_LIB_DIR}/libkleidicv_thread.a")

add_library(opencv_kleidicv_hal STATIC IMPORTED)
set_target_properties(opencv_kleidicv_hal PROPERTIES IMPORTED_LOCATION "${OPENCV_LIB_DIR}/libkleidicv_hal.a")

add_library(opencv_tbb STATIC IMPORTED)
set_target_properties(opencv_tbb PROPERTIES IMPORTED_LOCATION "${OPENCV_LIB_DIR}/libtbb.a")

add_library(opencv_cpufeatures STATIC IMPORTED)
set_target_properties(opencv_cpufeatures PROPERTIES IMPORTED_LOCATION "${OPENCV_LIB_DIR}/libcpufeatures.a")

add_library(opencv_ittnotify STATIC IMPORTED)
set_target_properties(opencv_ittnotify PROPERTIES IMPORTED_LOCATION "${OPENCV_LIB_DIR}/libittnotify.a")

# --- Prebuilt LiteRT 2.5.0 C API (Apache 2.0, supports SQRT v2 + XNNPACK + 16KB align) ---
set(LITERT_INCLUDE_DIR "${THIRD_PARTY_DIR}/litert/headers")
set(LITERT_LIB_PATH "${THIRD_PARTY_DIR}/litert/lib/${ANDROID_ABI}/libLiteRt.so")

add_library(litert_c SHARED IMPORTED)
set_target_properties(litert_c PROPERTIES IMPORTED_LOCATION "${LITERT_LIB_PATH}")

# --- Header-only USearch v2.26.6 (Apache 2.0, exact parity with Python usearch==2.26.6) ---
set(USEARCH_INCLUDE_DIR "${THIRD_PARTY_DIR}/usearch/include")

add_library(mtgvision SHARED
    LiteRtRunner.cpp
    VectorStore.cpp
    ByteTracker.cpp
    YuvWarp.cpp
    MtgVisionEngine.cpp
    jni_bridge.cpp
)

target_include_directories(mtgvision PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${OPENCV_INCLUDE_DIR}"
    "${LITERT_INCLUDE_DIR}"
    "${LITERT_INCLUDE_DIR}/external/org_tensorflow"
    "${USEARCH_INCLUDE_DIR}"
)

target_compile_definitions(mtgvision PRIVATE
    USEARCH_USE_SIMSIMD=0
    USEARCH_USE_FP16LIB=0
    USEARCH_USE_OPENMP=0
)

target_compile_options(mtgvision PRIVATE
    -O3
    -ffunction-sections
    -fdata-sections
    -fexceptions
    -frtti
    -Wno-deprecated-declarations
    -Wno-unused-parameter
)

target_link_options(mtgvision PRIVATE
    -Wl,--gc-sections
    -Wl,-z,max-page-size=16384
)

# Wrap OpenCV static libs in start/end-group to resolve internal HAL/TBB cycles cleanly
target_link_libraries(mtgvision
    -Wl,--start-group
    opencv_imgproc
    opencv_core
    opencv_kleidicv
    opencv_kleidicv_thread
    opencv_kleidicv_hal
    opencv_tegra_hal
    opencv_tbb
    opencv_cpufeatures
    opencv_ittnotify
    -Wl,--end-group
    litert_c
    android
    log
    dl
    m
    z
)
