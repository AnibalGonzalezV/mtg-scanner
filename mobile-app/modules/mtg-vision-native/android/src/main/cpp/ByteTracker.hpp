#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace mtgvision {

enum class TrackStatus : uint8_t {
    kScanning = 0,
    kLowConfidence = 1,
    kLocked = 2,
    kRejected = 3
};

struct DetectionQuad {
    float score = 0.0f;
    std::array<float, 4> boxXyxy{};    // [x1, y1, x2, y2] in normalized [0, 1] camera frame coords
    std::array<float, 8> corners{};    // [x0,y0..x3,y3] normalized [0, 1]
};

struct TrackState {
    uint32_t trackId = 0;
    float score = 0.0f;
    std::array<float, 4> boxXyxy{};
    std::array<float, 8> corners{};    // EMA-smoothed
    int framesSinceSeen = 0;
    bool needsIdentification = true;
    int reIdAttempts = 0;
    int64_t lastReIdMs = 0;
    float bestGlareRatio = 1.0f;
    float bestSharpness = 0.0f;
    TrackStatus status = TrackStatus::kScanning;
    uint32_t cardId = 0;
    uint8_t faceIndex = 0;
    float cosineSim = 0.0f;
    bool hasLumaSig = false;
    int lumaChangeStreak = 0;
    std::array<uint8_t, 64> lumaSig{}; // 8x8 smoothed luminance fingerprint to detect card swap
};

/**
 * Lightweight IoU tracker with EMA corner smoothing for stable 60 FPS Skia AR pills.
 * Keeps already-identified tracks locked without re-running Lane 2 embedding.
 */
class ByteTracker {
public:
    static constexpr size_t kMaxActiveTracks = 16;
    static constexpr int kMaxVisibleMissedFrames = 2;

    ByteTracker(float iouThresh = 0.35f, int maxMissedFrames = 6, float emaAlpha = 0.45f);

    std::vector<TrackState>& update(const std::vector<DetectionQuad>& dets, int64_t nowMs);
    TrackState* findById(uint32_t trackId);
    void reset();

private:
    float iouThresh_;
    int maxMissedFrames_;
    float emaAlpha_;
    uint32_t nextTrackId_ = 1;
    std::vector<TrackState> tracks_;
};

}  // namespace mtgvision
