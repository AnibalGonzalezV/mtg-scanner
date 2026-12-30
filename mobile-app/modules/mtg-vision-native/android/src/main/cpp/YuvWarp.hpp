#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace mtgvision {

struct LetterboxMeta {
    float scale = 1.0f;
    float padX = 0.0f;
    float padY = 0.0f;
    int srcW = 0;
    int srcH = 0;
};

struct QualityMetrics {
    float sharpnessLaplacianVar = 0.0f;
    float specularGlareRatio = 0.0f; // fraction [0, 1] of blown-out low-sat pixels
};

/**
 * FAST PATH Lane 1: converts Android Camera2 YUV_420_888 planes DIRECTLY into a letterboxed
 * 512x512 int8_t tensor via a 256-entry quantization LUT (zero float32, zero nearbyint).
 */
LetterboxMeta yuv420ToLetterboxI8Lut(
    const uint8_t* yPlane, int yRowStride,
    const uint8_t* uPlane, int uRowStride, int uPixelStride,
    const uint8_t* vPlane, int vRowStride, int vPixelStride,
    int srcW, int srcH,
    int rotationDegrees,
    const std::array<int8_t, 256>& quantLut,
    std::vector<int8_t>& outI8
);

/**
 * Extracts ONLY the card ROI bounding box from YUV_420_888 into a compact upright RGB uint8 buffer,
 * returning the 4 corners remapped into ROI-local pixel coordinates (avoids converting 1280x720!).
 */
bool extractCardRoiRgbFromYuv(
    const uint8_t* yPlane, int yRowStride,
    const uint8_t* uPlane, int uRowStride, int uPixelStride,
    const uint8_t* vPlane, int vRowStride, int vPixelStride,
    int srcW, int srcH,
    int rotationDegrees,
    const std::array<float, 8>& cornersNorm,
    std::vector<uint8_t>& outRoiRgb,
    int& outRoiW, int& outRoiH,
    std::array<float, 8>& outLocalCornersPx
);

/**
 * FAST PATH Lane 2: perspective-warps a compact ROI RGB buffer into 160x224 and quantizes
 * directly into int8_t via LUT (zero float32 / nearbyint loop).
 */
QualityMetrics warpRoiToI8Lut160x224(
    const std::vector<uint8_t>& roiRgb,
    int roiW, int roiH,
    const std::array<float, 8>& localCornersPx,
    const std::array<int8_t, 256>& quantLut,
    std::vector<int8_t>& outI8,
    bool rotate180 = false
);

/** Fallback FP32 path kept for unquantized models. */
LetterboxMeta yuv420ToLetterboxRgb512(
    const uint8_t* yPlane, int yRowStride,
    const uint8_t* uPlane, int uRowStride, int uPixelStride,
    const uint8_t* vPlane, int vRowStride, int vPixelStride,
    int srcW, int srcH,
    int rotationDegrees,
    std::vector<float>& outRgb512Float
);

QualityMetrics warpRoiToFloat160x224(
    const std::vector<uint8_t>& roiRgb,
    int roiW, int roiH,
    const std::array<float, 8>& localCornersPx,
    std::vector<float>& outRgb160x224Float,
    bool rotate180 = false
);

}  // namespace mtgvision
