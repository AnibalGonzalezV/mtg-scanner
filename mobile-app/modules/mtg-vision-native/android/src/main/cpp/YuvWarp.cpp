#include "YuvWarp.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace mtgvision {

static inline void yuvToRgbFast(int y, int u, int v, uint8_t& r, uint8_t& g, uint8_t& b) {
    int c = y - 16;
    if (c < 0) c = 0;
    int d = u - 128;
    int e = v - 128;
    int rr = (298 * c + 409 * e + 128) >> 8;
    int gg = (298 * c - 100 * d - 208 * e + 128) >> 8;
    int bb = (298 * c + 516 * d + 128) >> 8;
    r = static_cast<uint8_t>(rr < 0 ? 0 : (rr > 255 ? 255 : rr));
    g = static_cast<uint8_t>(gg < 0 ? 0 : (gg > 255 ? 255 : gg));
    b = static_cast<uint8_t>(bb < 0 ? 0 : (bb > 255 ? 255 : bb));
}

LetterboxMeta yuv420ToLetterboxI8Lut(
    const uint8_t* yPlane, int yRowStride,
    const uint8_t* uPlane, int uRowStride, int uPixelStride,
    const uint8_t* vPlane, int vRowStride, int vPixelStride,
    int srcW, int srcH,
    int rotationDegrees,
    const std::array<int8_t, 256>& quantLut,
    std::vector<int8_t>& outI8
) {
    constexpr int kTarget = 512;
    constexpr size_t kTotalBytes = static_cast<size_t>(kTarget) * kTarget * 3;
    const bool swapWH = (rotationDegrees == 90 || rotationDegrees == 270);
    const int upW = swapWH ? srcH : srcW;
    const int upH = swapWH ? srcW : srcH;

    const float scale = std::min(static_cast<float>(kTarget) / upW, static_cast<float>(kTarget) / upH);
    const int nw = std::max(1, static_cast<int>(std::lround(upW * scale)));
    const int nh = std::max(1, static_cast<int>(std::lround(upH * scale)));
    const int padX = (kTarget - nw) / 2;
    const int padY = (kTarget - nh) / 2;

    if (outI8.size() != kTotalBytes) {
        outI8.resize(kTotalBytes);
    }
    const int8_t padVal = quantLut[114];
    std::memset(outI8.data(), static_cast<uint8_t>(padVal), kTotalBytes);

    // Precompute integer fixed-point mapping tables (16.16) to eliminate float division in inner loop
    const int invScaleFp = static_cast<int>((1.0f / scale) * 65536.0f);
    std::array<int, kTarget> mapX{};
    std::array<int, kTarget> mapY{};
    for (int rx = 0; rx < nw; ++rx) {
        mapX[rx] = std::clamp((rx * invScaleFp) >> 16, 0, upW - 1);
    }
    for (int ry = 0; ry < nh; ++ry) {
        mapY[ry] = std::clamp((ry * invScaleFp) >> 16, 0, upH - 1);
    }

    int8_t* dstBase = outI8.data();
    const int8_t* lut = quantLut.data();

    for (int ry = 0; ry < nh; ++ry) {
        const int dy = mapY[ry];
        int8_t* dstRow = dstBase + (static_cast<size_t>(padY + ry) * kTarget + padX) * 3;
        for (int rx = 0; rx < nw; ++rx) {
            const int dx = mapX[rx];
            int sx = dx, sy = dy;
            if (rotationDegrees == 90) {
                sx = dy;
                sy = srcH - 1 - dx;
            } else if (rotationDegrees == 180) {
                sx = srcW - 1 - dx;
                sy = srcH - 1 - dy;
            } else if (rotationDegrees == 270) {
                sx = srcW - 1 - dy;
                sy = dx;
            }

            const int yVal = yPlane[sy * yRowStride + sx];
            const int uvOff = (sy >> 1) * uRowStride + (sx >> 1) * uPixelStride;
            const int vOff = (sy >> 1) * vRowStride + (sx >> 1) * vPixelStride;
            uint8_t r, g, b;
            yuvToRgbFast(yVal, uPlane[uvOff], vPlane[vOff], r, g, b);

            dstRow[rx * 3] = lut[r];
            dstRow[rx * 3 + 1] = lut[g];
            dstRow[rx * 3 + 2] = lut[b];
        }
    }

    return LetterboxMeta{scale, static_cast<float>(padX), static_cast<float>(padY), upW, upH};
}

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
) {
    const bool swapWH = (rotationDegrees == 90 || rotationDegrees == 270);
    const int upW = swapWH ? srcH : srcW;
    const int upH = swapWH ? srcW : srcH;

    float minX = 1e9f, minY = 1e9f, maxX = -1e9f, maxY = -1e9f;
    for (int i = 0; i < 4; ++i) {
        float px = cornersNorm[i * 2] * upW;
        float py = cornersNorm[i * 2 + 1] * upH;
        minX = std::min(minX, px);
        maxX = std::max(maxX, px);
        minY = std::min(minY, py);
        maxY = std::max(maxY, py);
    }

    constexpr int kMargin = 4;
    const int x0 = std::clamp(static_cast<int>(std::floor(minX)) - kMargin, 0, upW - 1);
    const int y0 = std::clamp(static_cast<int>(std::floor(minY)) - kMargin, 0, upH - 1);
    const int x1 = std::clamp(static_cast<int>(std::ceil(maxX)) + kMargin, 0, upW - 1);
    const int y1 = std::clamp(static_cast<int>(std::ceil(maxY)) + kMargin, 0, upH - 1);

    outRoiW = x1 - x0 + 1;
    outRoiH = y1 - y0 + 1;
    if (outRoiW < 16 || outRoiH < 16) {
        return false;
    }

    outRoiRgb.resize(static_cast<size_t>(outRoiW) * static_cast<size_t>(outRoiH) * 3);
    for (int ry = 0; ry < outRoiH; ++ry) {
        const int dy = y0 + ry;
        uint8_t* dstRow = outRoiRgb.data() + static_cast<size_t>(ry) * outRoiW * 3;
        for (int rx = 0; rx < outRoiW; ++rx) {
            const int dx = x0 + rx;
            int sx = dx, sy = dy;
            if (rotationDegrees == 90) {
                sx = dy;
                sy = srcH - 1 - dx;
            } else if (rotationDegrees == 180) {
                sx = srcW - 1 - dx;
                sy = srcH - 1 - dy;
            } else if (rotationDegrees == 270) {
                sx = srcW - 1 - dy;
                sy = dx;
            }
            const int yVal = yPlane[sy * yRowStride + sx];
            const int uOff = (sy >> 1) * uRowStride + (sx >> 1) * uPixelStride;
            const int vOff = (sy >> 1) * vRowStride + (sx >> 1) * vPixelStride;
            yuvToRgbFast(yVal, uPlane[uOff], vPlane[vOff], dstRow[rx * 3], dstRow[rx * 3 + 1], dstRow[rx * 3 + 2]);
        }
    }

    for (int i = 0; i < 4; ++i) {
        outLocalCornersPx[i * 2] = cornersNorm[i * 2] * upW - static_cast<float>(x0);
        outLocalCornersPx[i * 2 + 1] = cornersNorm[i * 2 + 1] * upH - static_cast<float>(y0);
    }
    return true;
}

static QualityMetrics computeWarpedQuality(const cv::Mat& warpedRgb) {
    cv::Mat gray, lap;
    cv::cvtColor(warpedRgb, gray, cv::COLOR_RGB2GRAY);
    cv::Laplacian(gray, lap, CV_32F);
    cv::Scalar mean, stddev;
    cv::meanStdDev(lap, mean, stddev);

    int glarePixels = 0;
    const int kH = warpedRgb.rows;
    const int kW = warpedRgb.cols;
    for (int y = 0; y < kH; ++y) {
        const cv::Vec3b* row = warpedRgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < kW; ++x) {
            uint8_t r = row[x][0];
            uint8_t g = row[x][1];
            uint8_t b = row[x][2];
            uint8_t mx = std::max({r, g, b});
            uint8_t mn = std::min({r, g, b});
            if (mx > 245 && (mx - mn) < 28) glarePixels++;
        }
    }
    QualityMetrics qm;
    qm.sharpnessLaplacianVar = static_cast<float>(stddev[0] * stddev[0]);
    qm.specularGlareRatio = static_cast<float>(glarePixels) / static_cast<float>(kW * kH);
    return qm;
}

QualityMetrics warpRoiToI8Lut160x224(
    const std::vector<uint8_t>& roiRgb,
    int roiW, int roiH,
    const std::array<float, 8>& localCornersPx,
    const std::array<int8_t, 256>& quantLut,
    std::vector<int8_t>& outI8,
    bool rotate180
) {
    constexpr int kW = 160;
    constexpr int kH = 224;
    cv::Mat srcMat(roiH, roiW, CV_8UC3, const_cast<uint8_t*>(roiRgb.data()));
    cv::Point2f srcPts[4];
    for (int i = 0; i < 4; ++i) {
        srcPts[i] = cv::Point2f(localCornersPx[i * 2], localCornersPx[i * 2 + 1]);
    }
    cv::Point2f dstPts[4] = {
        {0.0f, 0.0f}, {static_cast<float>(kW), 0.0f},
        {static_cast<float>(kW), static_cast<float>(kH)}, {0.0f, static_cast<float>(kH)}
    };

    cv::Mat H = cv::getPerspectiveTransform(srcPts, dstPts);
    cv::Mat warped(kH, kW, CV_8UC3);
    cv::warpPerspective(srcMat, warped, H, cv::Size(kW, kH), cv::INTER_LINEAR);
    if (rotate180) {
        cv::rotate(warped, warped, cv::ROTATE_180);
    }

    QualityMetrics qm = computeWarpedQuality(warped);

    constexpr size_t kTotal = static_cast<size_t>(kW) * kH * 3;
    if (outI8.size() != kTotal) outI8.resize(kTotal);
    const uint8_t* src = warped.data;
    int8_t* dst = outI8.data();
    const int8_t* lut = quantLut.data();
    for (size_t i = 0; i < kTotal; ++i) {
        dst[i] = lut[src[i]];
    }
    return qm;
}

LetterboxMeta yuv420ToLetterboxRgb512(
    const uint8_t* yPlane, int yRowStride,
    const uint8_t* uPlane, int uRowStride, int uPixelStride,
    const uint8_t* vPlane, int vRowStride, int vPixelStride,
    int srcW, int srcH,
    int rotationDegrees,
    std::vector<float>& outRgb512Float
) {
    constexpr int kTarget = 512;
    constexpr size_t kTotal = static_cast<size_t>(kTarget) * kTarget * 3;
    static const std::array<float, 256> kByteToUnit = [] {
        std::array<float, 256> lut{};
        for (int i = 0; i < 256; ++i) {
            lut[static_cast<size_t>(i)] = static_cast<float>(i) * (1.0f / 255.0f);
        }
        return lut;
    }();

    const bool swapWH = (rotationDegrees == 90 || rotationDegrees == 270);
    const int upW = swapWH ? srcH : srcW;
    const int upH = swapWH ? srcW : srcH;
    const float scale = std::min(static_cast<float>(kTarget) / upW, static_cast<float>(kTarget) / upH);
    const int nw = std::max(1, static_cast<int>(std::lround(upW * scale)));
    const int nh = std::max(1, static_cast<int>(std::lround(upH * scale)));
    const int padX = (kTarget - nw) / 2;
    const int padY = (kTarget - nh) / 2;

    if (outRgb512Float.size() != kTotal) {
        outRgb512Float.resize(kTotal);
    }
    const float padVal = kByteToUnit[114];
    float* dstBase = outRgb512Float.data();
    // Fill only border letterbox bands (avoids rewriting the active frame region twice)
    if (padY > 0) {
        std::fill_n(dstBase, static_cast<size_t>(padY) * kTarget * 3, padVal);
        const int botStart = padY + nh;
        if (botStart < kTarget) {
            std::fill_n(
                dstBase + static_cast<size_t>(botStart) * kTarget * 3,
                static_cast<size_t>(kTarget - botStart) * kTarget * 3,
                padVal
            );
        }
    }

    // Precompute integer fixed-point mapping tables (16.16) to eliminate float division per pixel
    const int invScaleFp = static_cast<int>((1.0f / scale) * 65536.0f);
    std::array<int, kTarget> mapX{};
    std::array<int, kTarget> mapY{};
    for (int rx = 0; rx < nw; ++rx) {
        mapX[rx] = std::clamp((rx * invScaleFp) >> 16, 0, upW - 1);
    }
    for (int ry = 0; ry < nh; ++ry) {
        mapY[ry] = std::clamp((ry * invScaleFp) >> 16, 0, upH - 1);
    }

    const float* lut = kByteToUnit.data();
    const int rightPadStart = padX + nw;
    for (int ry = 0; ry < nh; ++ry) {
        const int dy = mapY[ry];
        float* rowPtr = dstBase + static_cast<size_t>(padY + ry) * kTarget * 3;
        if (padX > 0) {
            std::fill_n(rowPtr, static_cast<size_t>(padX) * 3, padVal);
        }
        float* dstRow = rowPtr + static_cast<size_t>(padX) * 3;
        for (int rx = 0; rx < nw; ++rx) {
            const int dx = mapX[rx];
            int sx = dx, sy = dy;
            if (rotationDegrees == 90) { sx = dy; sy = srcH - 1 - dx; }
            else if (rotationDegrees == 180) { sx = srcW - 1 - dx; sy = srcH - 1 - dy; }
            else if (rotationDegrees == 270) { sx = srcW - 1 - dy; sy = dx; }
            uint8_t r, g, b;
            yuvToRgbFast(
                yPlane[sy * yRowStride + sx],
                uPlane[(sy >> 1) * uRowStride + (sx >> 1) * uPixelStride],
                vPlane[(sy >> 1) * vRowStride + (sx >> 1) * vPixelStride],
                r, g, b
            );
            dstRow[rx * 3] = lut[r];
            dstRow[rx * 3 + 1] = lut[g];
            dstRow[rx * 3 + 2] = lut[b];
        }
        if (rightPadStart < kTarget) {
            std::fill_n(
                rowPtr + static_cast<size_t>(rightPadStart) * 3,
                static_cast<size_t>(kTarget - rightPadStart) * 3,
                padVal
            );
        }
    }
    return LetterboxMeta{scale, static_cast<float>(padX), static_cast<float>(padY), upW, upH};
}

QualityMetrics warpRoiToFloat160x224(
    const std::vector<uint8_t>& roiRgb,
    int roiW, int roiH,
    const std::array<float, 8>& localCornersPx,
    std::vector<float>& outRgb160x224Float,
    bool rotate180
) {
    constexpr int kW = 160;
    constexpr int kH = 224;
    cv::Mat srcMat(roiH, roiW, CV_8UC3, const_cast<uint8_t*>(roiRgb.data()));
    cv::Point2f srcPts[4];
    for (int i = 0; i < 4; ++i) {
        srcPts[i] = cv::Point2f(localCornersPx[i * 2], localCornersPx[i * 2 + 1]);
    }
    cv::Point2f dstPts[4] = {
        {0.0f, 0.0f}, {static_cast<float>(kW), 0.0f},
        {static_cast<float>(kW), static_cast<float>(kH)}, {0.0f, static_cast<float>(kH)}
    };
    cv::Mat H = cv::getPerspectiveTransform(srcPts, dstPts);
    cv::Mat warped(kH, kW, CV_8UC3);
    cv::warpPerspective(srcMat, warped, H, cv::Size(kW, kH), cv::INTER_LINEAR);
    if (rotate180) cv::rotate(warped, warped, cv::ROTATE_180);

    QualityMetrics qm = computeWarpedQuality(warped);
    constexpr size_t kTotal = static_cast<size_t>(kW) * kH * 3;
    outRgb160x224Float.resize(kTotal);
    const uint8_t* src = warped.data;
    for (size_t i = 0; i < kTotal; ++i) {
        outRgb160x224Float[i] = src[i] * (1.0f / 255.0f);
    }
    return qm;
}

}  // namespace mtgvision
