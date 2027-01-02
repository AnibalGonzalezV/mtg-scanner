#include "MtgVisionEngine.hpp"
#include "YuvWarp.hpp"

#include <android/log.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>

#define LOG_TAG "MtgVisionEngine"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

namespace mtgvision {

static constexpr float kDetConfThresh = 0.85f;
static constexpr float kNmsIoUThresh = 0.45f;
static constexpr int kMaxDetections = 16;
static constexpr float kMinMatchSimThresh = 0.72f;
static constexpr float kRot180SimThresh = 0.62f;
static constexpr float kLockedSimThresh = 0.80f;
static constexpr float kMaxGlareRatio = 0.18f;
static constexpr size_t kMaxQueueJobs = 12;

int64_t MtgVisionEngine::nowMs() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

float MtgVisionEngine::readProcessRssMb() {
    std::ifstream statm("/proc/self/statm");
    long totalPages = 0, rssPages = 0;
    if (statm >> totalPages >> rssPages) {
        return (static_cast<float>(rssPages) * 4096.0f) / (1024.0f * 1024.0f);
    }
    return 0.0f;
}

static bool isValidCardQuad(const std::array<float, 8>& c) {
    // Expects ISOTROPIC normalized [0, 1] square coordinates (512x512 space), NOT stretched by srcW/srcH!
    for (int i = 0; i < 4; ++i) {
        int j = (i + 1) % 4;
        int k = (i + 2) % 4;
        float e1x = c[j * 2] - c[i * 2];
        float e1y = c[j * 2 + 1] - c[i * 2 + 1];
        float e2x = c[k * 2] - c[j * 2];
        float e2y = c[k * 2 + 1] - c[j * 2 + 1];
        if ((e1x * e2y - e1y * e2x) <= 0.0f) return false;
    }
    auto edgeLen = [&](int a, int b) {
        float dx = c[b * 2] - c[a * 2];
        float dy = c[b * 2 + 1] - c[a * 2 + 1];
        return std::sqrt(dx * dx + dy * dy);
    };
    float shortAvg = 0.5f * (edgeLen(0, 1) + edgeLen(2, 3));
    float longAvg = 0.5f * (edgeLen(1, 2) + edgeLen(3, 0));
    if (longAvg < 0.04f) return false;
    float ratio = shortAvg / longAvg;
    return ratio >= 0.52f && ratio <= 0.92f;
}

static float boxIoU(const std::array<float, 4>& a, const std::array<float, 4>& b) {
    float x1 = std::max(a[0], b[0]);
    float y1 = std::max(a[1], b[1]);
    float x2 = std::min(a[2], b[2]);
    float y2 = std::min(a[3], b[3]);
    float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    float areaA = std::max(0.0f, a[2] - a[0]) * std::max(0.0f, a[3] - a[1]);
    float areaB = std::max(0.0f, b[2] - b[0]) * std::max(0.0f, b[3] - b[1]);
    return inter / std::max(areaA + areaB - inter, 1e-6f);
}

static std::vector<DetectionQuad> decodeYoloxQuad(
    const std::vector<float>& objScores,
    const std::vector<float>& boxQuadsNorm,
    const LetterboxMeta& lb
) {
    const size_t numAnchors = objScores.size();
    if (boxQuadsNorm.size() < numAnchors * 12) return {};

    std::vector<DetectionQuad> cands;
    cands.reserve(32);

    const float kSize = 512.0f;
    const float invW = 1.0f / (lb.scale * lb.srcW);
    const float invH = 1.0f / (lb.scale * lb.srcH);
    for (size_t i = 0; i < numAnchors; ++i) {
        float s = objScores[i];
        if (s < kDetConfThresh) continue;

        const float* p = &boxQuadsNorm[i * 12];
        float cx = p[0] * kSize;
        float cy = p[1] * kSize;
        float w = p[2] * kSize;
        float h = p[3] * kSize;

        DetectionQuad dq;
        dq.score = s;
        dq.boxXyxy = {
            ((cx - 0.5f * w) - lb.padX) * invW,
            ((cy - 0.5f * h) - lb.padY) * invH,
            ((cx + 0.5f * w) - lb.padX) * invW,
            ((cy + 0.5f * h) - lb.padY) * invH
        };
        std::array<float, 8> isoQuad{};
        for (int k = 0; k < 4; ++k) {
            isoQuad[k * 2] = p[4 + k * 2];
            isoQuad[k * 2 + 1] = p[4 + k * 2 + 1];
            dq.corners[k * 2] = (p[4 + k * 2] * kSize - lb.padX) * invW;
            dq.corners[k * 2 + 1] = (p[4 + k * 2 + 1] * kSize - lb.padY) * invH;
        }
        // Validate convexity & 63:88 MTG aspect ratio in ISOTROPIC 512x512 space before srcW/srcH unpadding!
        if (!isValidCardQuad(isoQuad)) continue;
        cands.push_back(dq);
    }

    std::sort(cands.begin(), cands.end(), [](const DetectionQuad& a, const DetectionQuad& b) {
        return a.score > b.score;
    });

    std::vector<DetectionQuad> kept;
    kept.reserve(kMaxDetections);
    for (const auto& c : cands) {
        if (kept.size() >= kMaxDetections) break;
        bool suppressed = false;
        for (const auto& k : kept) {
            if (boxIoU(c.boxXyxy, k.boxXyxy) > kNmsIoUThresh) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) kept.push_back(c);
    }
    return kept;
}

static void l2NormalizeInPlace(std::vector<float>& vec) {
    double sumSq = 0.0;
    for (float v : vec) {
        sumSq += static_cast<double>(v) * static_cast<double>(v);
    }
    double norm = std::sqrt(sumSq);
    if (norm <= 1e-12) return;
    float invNorm = static_cast<float>(1.0 / norm);
    for (float& v : vec) {
        v *= invNorm;
    }
}

MtgVisionEngine::MtgVisionEngine()
    : detector_(std::make_unique<LiteRtEngine>()),
      embedder_(std::make_unique<LiteRtEngine>()),
      vectorStore_(std::make_unique<VectorStore>()) {
    detI8Buf_.resize(512 * 512 * 3);
    detFloatBuf_.resize(512 * 512 * 3);
    worker_ = std::thread(&MtgVisionEngine::workerLoop, this);
}

MtgVisionEngine::~MtgVisionEngine() {
    stopWorker_.store(true);
    jobCv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

bool MtgVisionEngine::initialize(
    const std::string& detectorPath,
    const std::string& embedderPath,
    const std::string& baseIndexPath,
    const std::string& deltaIndexPath
) {
    // Keep 2 threads for Lane 1 detector so Cortex-A73 cores remain free for Camera2 preview & Skia UI
    bool detOk = !detectorPath.empty() && detector_->loadModel(detectorPath, 2);
    bool embOk = !embedderPath.empty() && embedder_->loadModel(embedderPath, 2);
    detUseInt8Lut_ = detOk && detector_->buildInputInt8Lut(detLut_);
    embUseInt8Lut_ = embOk && embedder_->buildInputInt8Lut(embLut_);

    bool baseOk = !baseIndexPath.empty() && vectorStore_->loadBase(baseIndexPath);
    if (!deltaIndexPath.empty()) {
        vectorStore_->loadDelta(deltaIndexPath);
    }
    LOGI("Engine init: det=%d(i8lut=%d,t=2) emb=%d(i8lut=%d,t=2) baseIdx=%d totalVecs=%zu",
         detOk, detUseInt8Lut_, embOk, embUseInt8Lut_, baseOk, vectorStore_->totalVectors());
    return detOk || embOk || baseOk;
}

bool MtgVisionEngine::reloadDeltaIndex(const std::string& deltaIndexPath) {
    if (deltaIndexPath.empty()) return false;
    return vectorStore_->loadDelta(deltaIndexPath);
}

void MtgVisionEngine::setOcrEnabled(bool enabled) {
    ocrEnabled_.store(enabled);
    if (!enabled) {
        std::lock_guard<std::mutex> lock(resultMutex_);
        ocrCrops_.clear();
    }
}

bool MtgVisionEngine::getCornerCropForOcr(
    uint32_t trackId,
    std::vector<uint8_t>& outRgba,
    int& outW,
    int& outH
) const {
    std::lock_guard<std::mutex> lock(resultMutex_);
    auto it = ocrCrops_.find(trackId);
    if (it == ocrCrops_.end() || it->second.rgba.empty()) return false;
    outRgba = it->second.rgba;
    outW = it->second.w;
    outH = it->second.h;
    return true;
}

static constexpr float kLumaChangeResetMad = 28.0f;
static constexpr int kLumaChangeStreakNeeded = 2;

static void sampleTrackLuma8x8(
    const uint8_t* yPlane, int yRowStride,
    int srcW, int srcH, int rotationDegrees,
    const std::array<float, 8>& cornersNorm,
    std::array<uint8_t, 64>& outSig
) {
    const bool swapWH = (rotationDegrees == 90 || rotationDegrees == 270);
    const int upW = swapWH ? srcH : srcW;
    const int upH = swapWH ? srcW : srcH;
    // 3x3 smoothed sample at each point of an 8x8 interior grid [0.15..0.85] (kills moire & 1px text jitter!)
    const auto& c = cornersNorm;
    for (int gy = 0; gy < 8; ++gy) {
        const float v = 0.15f + (0.70f * static_cast<float>(gy)) / 7.0f;
        const float lx = c[0] + (c[6] - c[0]) * v;
        const float ly = c[1] + (c[7] - c[1]) * v;
        const float rx = c[2] + (c[4] - c[2]) * v;
        const float ry = c[3] + (c[5] - c[3]) * v;
        for (int gx = 0; gx < 8; ++gx) {
            const float u = 0.15f + (0.70f * static_cast<float>(gx)) / 7.0f;
            const int cx = static_cast<int>((lx + (rx - lx) * u) * upW);
            const int cy = static_cast<int>((ly + (ry - ly) * u) * upH);
            int sum = 0;
            for (int oy = -4; oy <= 4; oy += 4) {
                for (int ox = -4; ox <= 4; ox += 4) {
                    const int dx = std::clamp(cx + ox, 0, upW - 1);
                    const int dy = std::clamp(cy + oy, 0, upH - 1);
                    int sx = dx, sy = dy;
                    if (rotationDegrees == 90) { sx = dy; sy = srcH - 1 - dx; }
                    else if (rotationDegrees == 180) { sx = srcW - 1 - dx; sy = srcH - 1 - dy; }
                    else if (rotationDegrees == 270) { sx = srcW - 1 - dy; sy = dx; }
                    sum += yPlane[sy * yRowStride + sx];
                }
            }
            outSig[gy * 8 + gx] = static_cast<uint8_t>(sum / 9);
        }
    }
}

static float lumaMad(const std::array<uint8_t, 64>& a, const std::array<uint8_t, 64>& b) {
    int sum = 0;
    for (size_t i = 0; i < 64; ++i) {
        sum += std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
    }
    return static_cast<float>(sum) / 64.0f;
}

void MtgVisionEngine::resetTracker() {
    {
        std::lock_guard<std::mutex> lock(jobMutex_);
        jobQueue_.clear();
    }
    tracker_.reset();
    std::lock_guard<std::mutex> lock(resultMutex_);
    resultMap_.clear();
    ocrCrops_.clear();
}

void MtgVisionEngine::workerLoop() {
    std::vector<int8_t> warpI8Buf(160 * 224 * 3);
    std::vector<float> warpFloatBuf;
    std::vector<std::vector<float>> embOuts;
    std::array<int8_t, kEmbeddingDim> queryI8{};

    while (!stopWorker_.load()) {
        Lane2Job job;
        {
            std::unique_lock<std::mutex> lock(jobMutex_);
            jobCv_.wait(lock, [&] { return stopWorker_.load() || !jobQueue_.empty(); });
            if (stopWorker_.load()) break;
            job = std::move(jobQueue_.front());
            jobQueue_.pop_front();
        }

        if (!embedder_->isLoaded() || !vectorStore_->isReady()) {
            continue;
        }

        auto t0 = std::chrono::steady_clock::now();
        QualityMetrics qm;
        bool embOk = false;

        if (embUseInt8Lut_) {
            qm = warpRoiToI8Lut160x224(
                job.roiRgb, job.roiW, job.roiH, job.localCornersPx, embLut_, warpI8Buf, false
            );
            embOk = embedder_->runInt8(warpI8Buf.data(), warpI8Buf.size(), embOuts);
        } else {
            qm = warpRoiToFloat160x224(
                job.roiRgb, job.roiW, job.roiH, job.localCornersPx, warpFloatBuf, false
            );
            embOk = embedder_->runFloat(warpFloatBuf.data(), warpFloatBuf.size(), embOuts);
        }

        std::vector<VectorMatch> matches;
        if (embOk && !embOuts.empty()) {
            l2NormalizeInPlace(embOuts[0]);
            quantizeEmbeddingI8(embOuts[0].data(), queryI8.data(), kEmbeddingDim);
            matches = vectorStore_->searchTopK(queryI8.data(), 3);
        }

        // Automatic 180-deg fallback when Top-1 similarity < 0.62
        if (!matches.empty() && matches[0].cosineSim < kRot180SimThresh) {
            bool emb180Ok = false;
            if (embUseInt8Lut_) {
                warpRoiToI8Lut160x224(
                    job.roiRgb, job.roiW, job.roiH, job.localCornersPx, embLut_, warpI8Buf, true
                );
                emb180Ok = embedder_->runInt8(warpI8Buf.data(), warpI8Buf.size(), embOuts);
            } else {
                warpRoiToFloat160x224(
                    job.roiRgb, job.roiW, job.roiH, job.localCornersPx, warpFloatBuf, true
                );
                emb180Ok = embedder_->runFloat(warpFloatBuf.data(), warpFloatBuf.size(), embOuts);
            }
            if (emb180Ok && !embOuts.empty()) {
                l2NormalizeInPlace(embOuts[0]);
                quantizeEmbeddingI8(embOuts[0].data(), queryI8.data(), kEmbeddingDim);
                auto matches180 = vectorStore_->searchTopK(queryI8.data(), 3);
                if (!matches180.empty() && matches180[0].cosineSim > matches[0].cosineSim) {
                    matches = std::move(matches180);
                }
            }
        }

        float dtMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
        lastLane2Ms_.store(dtMs);

        if (!matches.empty()) {
            const bool accepted = matches[0].cosineSim >= kMinMatchSimThresh;
            LOGI("L2 MATCH trk=%u cardId=%u face=%u sim=%.3f glare=%.2f accepted=%d dt=%.1fms roi=%dx%d",
                 job.trackId, matches[0].cardId, matches[0].faceIndex,
                 matches[0].cosineSim, qm.specularGlareRatio, accepted ? 1 : 0, dtMs,
                 job.roiW, job.roiH);

            if (accepted) {
                TrackIdResult res;
                res.cardId = matches[0].cardId;
                res.faceIndex = matches[0].faceIndex;
                res.cosineSim = matches[0].cosineSim;
                res.glareRatio = qm.specularGlareRatio;
                res.sharpness = qm.sharpnessLaplacianVar;
                res.status = (res.cosineSim >= kLockedSimThresh && qm.specularGlareRatio <= kMaxGlareRatio)
                    ? TrackStatus::kLocked
                    : TrackStatus::kLowConfidence;

                {
                    std::lock_guard<std::mutex> lock(resultMutex_);
                    resultMap_[job.trackId] = res;

                    // Optional bottom-left corner crop [0..45% W, 86..100% H] ONLY when OCR toggle is ON
                    if (ocrEnabled_.load() && job.roiW >= 32 && job.roiH >= 32) {
                        const int cw = std::max(16, static_cast<int>(job.roiW * 0.45f));
                        const int y0 = std::max(0, static_cast<int>(job.roiH * 0.86f));
                        const int ch = std::max(12, job.roiH - y0);
                        CornerCrop crop;
                        crop.w = cw;
                        crop.h = ch;
                        crop.rgba.resize(static_cast<size_t>(cw) * ch * 4);
                        for (int y = 0; y < ch; ++y) {
                            const uint8_t* srcRow = job.roiRgb.data() + static_cast<size_t>(y0 + y) * job.roiW * 3;
                            uint8_t* dstRow = crop.rgba.data() + static_cast<size_t>(y) * cw * 4;
                            for (int x = 0; x < cw; ++x) {
                                dstRow[x * 4] = srcRow[x * 3];
                                dstRow[x * 4 + 1] = srcRow[x * 3 + 1];
                                dstRow[x * 4 + 2] = srcRow[x * 3 + 2];
                                dstRow[x * 4 + 3] = 255;
                            }
                        }
                        if (ocrCrops_.size() >= 20) ocrCrops_.clear();
                        ocrCrops_[job.trackId] = std::move(crop);
                    }
                }
                cardsIdentified_.fetch_add(1);
            } else {
                // Record rejection so overlay hides non-card false positives cleanly (allows 1 delayed retry on focus)
                TrackIdResult rej;
                rej.cardId = 0;
                rej.faceIndex = 0;
                rej.cosineSim = matches[0].cosineSim;
                rej.glareRatio = qm.specularGlareRatio;
                rej.sharpness = qm.sharpnessLaplacianVar;
                rej.status = TrackStatus::kRejected;
                std::lock_guard<std::mutex> lock(resultMutex_);
                resultMap_[job.trackId] = rej;
            }
        }
    }
}

FrameOutput MtgVisionEngine::processYuvFrame(
    const uint8_t* yPlane, int yRowStride,
    const uint8_t* uPlane, int uRowStride, int uPixelStride,
    const uint8_t* vPlane, int vRowStride, int vPixelStride,
    int srcW, int srcH,
    int rotationDegrees
) {
    FrameOutput out;
    frameCounter_++;
    const bool runThisFrame = (frameCounter_ % 2 == 0) || framesProcessed_.load() == 0;

    if (!detector_->isLoaded() || !runThisFrame) {
        out.lane1Ms = lastLane1Ms_.load();
        out.lane2Ms = lastLane2Ms_.load();
        out.ramRssMb = readProcessRssMb();
        out.skippedFrame = true;
        return out;
    }

    auto t0 = std::chrono::steady_clock::now();
    static bool loggedFrameMeta = false;
    if (!loggedFrameMeta) {
        loggedFrameMeta = true;
        LOGI("FRAME0 src=%dx%d rot=%d yStride=%d uStride=%d uPx=%d vStride=%d vPx=%d",
             srcW, srcH, rotationDegrees, yRowStride, uRowStride, uPixelStride, vRowStride, vPixelStride);
    }
    LetterboxMeta lb;
    bool detOk = false;

    if (detUseInt8Lut_) {
        lb = yuv420ToLetterboxI8Lut(
            yPlane, yRowStride, uPlane, uRowStride, uPixelStride, vPlane, vRowStride, vPixelStride,
            srcW, srcH, rotationDegrees, detLut_, detI8Buf_
        );
        detOk = detector_->runInt8(detI8Buf_.data(), detI8Buf_.size(), detOutputs_);
    } else {
        lb = yuv420ToLetterboxRgb512(
            yPlane, yRowStride, uPlane, uRowStride, uPixelStride, vPlane, vRowStride, vPixelStride,
            srcW, srcH, rotationDegrees, detFloatBuf_
        );
        detOk = detector_->runFloat(detFloatBuf_.data(), detFloatBuf_.size(), detOutputs_);
    }

    std::vector<DetectionQuad> dets;
    if (detOk && detOutputs_.size() >= 2) {
        const auto& out0 = detOutputs_[0];
        const auto& out1 = detOutputs_[1];
        if (out0.size() < out1.size()) {
            dets = decodeYoloxQuad(out0, out1, lb);
        } else {
            dets = decodeYoloxQuad(out1, out0, lb);
        }
    }

    int64_t now = nowMs();
    auto& tracks = tracker_.update(dets, now);

    // Sync Lane 2 results back into tracks + detect card swaps in the same screen position via 8x8 luma MAD
    {
        std::lock_guard<std::mutex> lock(resultMutex_);
        for (auto& t : tracks) {
            bool triggeredSwap = false;
            if (t.framesSinceSeen == 0) {
                std::array<uint8_t, 64> curSig{};
                sampleTrackLuma8x8(yPlane, yRowStride, srcW, srcH, rotationDegrees, t.corners, curSig);
                if (t.hasLumaSig && t.status != TrackStatus::kScanning) {
                    const float mad = lumaMad(t.lumaSig, curSig);
                    if (mad > kLumaChangeResetMad) {
                        t.lumaChangeStreak++;
                        if (t.lumaChangeStreak >= kLumaChangeStreakNeeded) {
                            LOGI("TRK SWAP trk=%u mad=%.1f -> silent re-ID", t.trackId, mad);
                            // Keep existing cardId/pill visible until Lane 2 resolves (ZERO flicker!)
                            t.lumaChangeStreak = 0;
                            t.reIdAttempts = 0;
                            t.lastReIdMs = 0;
                            t.needsIdentification = true;
                            t.lumaSig = curSig;
                            triggeredSwap = true;
                        }
                    } else {
                        t.lumaChangeStreak = 0;
                    }
                } else if (!t.hasLumaSig) {
                    t.lumaSig = curSig;
                    t.hasLumaSig = true;
                    t.lumaChangeStreak = 0;
                }
            }

            auto it = resultMap_.find(t.trackId);
            if (it != resultMap_.end()) {
                t.cardId = it->second.cardId;
                t.faceIndex = it->second.faceIndex;
                t.cosineSim = it->second.cosineSim;
                t.status = it->second.status;
                if (t.status == TrackStatus::kLocked && !triggeredSwap) {
                    t.needsIdentification = false;
                }
            }
        }
    }

    // Dispatch ONLY compact card ROIs directly extracted from YUV (zero 1280x720 full-frame RGB copy!)
    for (auto& t : tracks) {
        if (!t.needsIdentification || t.framesSinceSeen > 0) continue;
        size_t qLen = 0;
        {
            std::lock_guard<std::mutex> lock(jobMutex_);
            qLen = jobQueue_.size();
        }
        if (qLen >= kMaxQueueJobs) break;

        Lane2Job job;
        if (!extractCardRoiRgbFromYuv(
                yPlane, yRowStride, uPlane, uRowStride, uPixelStride, vPlane, vRowStride, vPixelStride,
                srcW, srcH, rotationDegrees, t.corners,
                job.roiRgb, job.roiW, job.roiH, job.localCornersPx)) {
            t.needsIdentification = false;
            continue;
        }
        job.trackId = t.trackId;
        job.enqueuedMs = now;
        if (t.framesSinceSeen == 0) {
            sampleTrackLuma8x8(yPlane, yRowStride, srcW, srcH, rotationDegrees, t.corners, t.lumaSig);
            t.hasLumaSig = true;
        }
        {
            std::lock_guard<std::mutex> lock(jobMutex_);
            jobQueue_.push_back(std::move(job));
        }
        t.needsIdentification = false;
        t.reIdAttempts++;
        t.lastReIdMs = now;
        jobCv_.notify_one();
    }

    float dtMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    lastLane1Ms_.store(dtMs);
    uint64_t fp = framesProcessed_.fetch_add(1) + 1;

    float rss = readProcessRssMb();
    out.lane1Ms = dtMs;
    out.lane2Ms = lastLane2Ms_.load();
    out.ramRssMb = rss;
    {
        std::lock_guard<std::mutex> lock(jobMutex_);
        out.queueDepth = static_cast<int>(jobQueue_.size());
    }

    // Filter overlay tracks: hide stale missed frames and L2-rejected non-card false positives
    out.tracks.reserve(ByteTracker::kMaxActiveTracks);
    for (const auto& t : tracks) {
        if (t.framesSinceSeen > ByteTracker::kMaxVisibleMissedFrames) continue;
        if (t.status == TrackStatus::kRejected) continue;
        TrackSnapshot ts;
        ts.trackId = t.trackId;
        ts.cardId = t.cardId;
        ts.faceIndex = t.faceIndex;
        ts.status = static_cast<uint8_t>(t.status);
        ts.score = t.score;
        ts.cosineSim = t.cosineSim;
        ts.cornersNorm = t.corners;
        out.tracks.push_back(ts);
    }

    if (fp % 30 == 0) {
        LOGI("PERF f=%llu L1=%.1fms L2=%.1fms RSS=%.0fMB Q=%d visibleTrk=%zu totalTrk=%zu",
             static_cast<unsigned long long>(fp), dtMs, out.lane2Ms, rss, out.queueDepth,
             out.tracks.size(), tracks.size());
    }
    return out;
}

TelemetrySnapshot MtgVisionEngine::getTelemetry() const {
    TelemetrySnapshot t;
    t.detectorLoaded = detector_->isLoaded();
    t.embedderLoaded = embedder_->isLoaded();
    t.indexVectors = vectorStore_->totalVectors();
    t.lane1Ms = lastLane1Ms_.load();
    t.lane2Ms = lastLane2Ms_.load();
    t.ramRssMb = readProcessRssMb();
    t.framesProcessed = framesProcessed_.load();
    t.cardsIdentified = cardsIdentified_.load();
    return t;
}

}  // namespace mtgvision
