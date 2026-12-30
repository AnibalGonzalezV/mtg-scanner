#pragma once

#include "ByteTracker.hpp"
#include "LiteRtRunner.hpp"
#include "VectorStore.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace mtgvision {

struct TrackSnapshot {
    uint32_t trackId = 0;
    uint32_t cardId = 0;
    uint8_t faceIndex = 0;
    uint8_t status = 0;   // 0=SCANNING, 1=LOW_CONFIDENCE, 2=LOCKED
    float score = 0.0f;
    float cosineSim = 0.0f;
    std::array<float, 8> cornersNorm{};
};

struct FrameOutput {
    std::vector<TrackSnapshot> tracks;
    float lane1Ms = 0.0f;
    float lane2Ms = 0.0f;
    float ramRssMb = 0.0f;
    int queueDepth = 0;
    bool skippedFrame = false;
};

struct TelemetrySnapshot {
    bool detectorLoaded = false;
    bool embedderLoaded = false;
    size_t indexVectors = 0;
    float lane1Ms = 0.0f;
    float lane2Ms = 0.0f;
    float ramRssMb = 0.0f;
    int queueDepth = 0;
    uint64_t framesProcessed = 0;
    uint64_t cardsIdentified = 0;
};

class MtgVisionEngine {
public:
    MtgVisionEngine();
    ~MtgVisionEngine();

    bool initialize(
        const std::string& detectorPath,
        const std::string& embedderPath,
        const std::string& baseIndexPath,
        const std::string& deltaIndexPath
    );

    FrameOutput processYuvFrame(
        const uint8_t* yPlane, int yRowStride,
        const uint8_t* uPlane, int uRowStride, int uPixelStride,
        const uint8_t* vPlane, int vRowStride, int vPixelStride,
        int srcW, int srcH,
        int rotationDegrees
    );

    void resetTracker();
    bool reloadDeltaIndex(const std::string& deltaIndexPath);
    void setOcrEnabled(bool enabled);
    /** Returns RGBA uint8 buffer of bottom-left corner [0..45%, 86..100%] for ML Kit OCR. */
    bool getCornerCropForOcr(uint32_t trackId, std::vector<uint8_t>& outRgba, int& outW, int& outH) const;
    TelemetrySnapshot getTelemetry() const;

private:
    struct Lane2Job {
        uint32_t trackId = 0;
        std::array<float, 8> localCornersPx{};
        std::vector<uint8_t> roiRgb;   // ONLY the card ROI (~60-90 KB, NEVER full 1280x720!)
        int roiW = 0;
        int roiH = 0;
        int64_t enqueuedMs = 0;
    };

    struct CornerCrop {
        std::vector<uint8_t> rgba;
        int w = 0;
        int h = 0;
    };

    struct TrackIdResult {
        uint32_t cardId = 0;
        uint8_t faceIndex = 0;
        float cosineSim = 0.0f;
        TrackStatus status = TrackStatus::kScanning;
        float glareRatio = 0.0f;
        float sharpness = 0.0f;
    };

    void workerLoop();
    static float readProcessRssMb();
    static int64_t nowMs();

    std::unique_ptr<LiteRtEngine> detector_;
    std::unique_ptr<LiteRtEngine> embedder_;
    std::unique_ptr<VectorStore> vectorStore_;
    ByteTracker tracker_;

    // Precomputed 256-entry RGB->INT8 LUTs (zero float32/nearbyint on hot paths)
    bool detUseInt8Lut_ = false;
    bool embUseInt8Lut_ = false;
    std::array<int8_t, 256> detLut_{};
    std::array<int8_t, 256> embLut_{};

    // Reusable Lane 1 buffers (zero per-frame allocations)
    std::vector<int8_t> detI8Buf_;
    std::vector<float> detFloatBuf_;
    std::vector<std::vector<float>> detOutputs_;

    // Lane 2 worker thread & bounded queue (max 12 ROI jobs)
    std::thread worker_;
    std::atomic<bool> stopWorker_{false};
    std::atomic<bool> ocrEnabled_{false};
    std::mutex jobMutex_;
    std::condition_variable jobCv_;
    std::deque<Lane2Job> jobQueue_;

    // Results map written by Lane 2, read by Lane 1
    mutable std::mutex resultMutex_;
    std::unordered_map<uint32_t, TrackIdResult> resultMap_;
    std::unordered_map<uint32_t, CornerCrop> ocrCrops_;

    // Telemetry atomics
    std::atomic<float> lastLane1Ms_{0.0f};
    std::atomic<float> lastLane2Ms_{0.0f};
    std::atomic<uint64_t> framesProcessed_{0};
    std::atomic<uint64_t> cardsIdentified_{0};
    int frameCounter_ = 0;
};

}  // namespace mtgvision
