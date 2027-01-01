#include "ByteTracker.hpp"

#include <algorithm>
#include <cmath>

namespace mtgvision {

static float computeIoU(const std::array<float, 4>& a, const std::array<float, 4>& b) {
    float x1 = std::max(a[0], b[0]);
    float y1 = std::max(a[1], b[1]);
    float x2 = std::min(a[2], b[2]);
    float y2 = std::min(a[3], b[3]);
    float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    float areaA = std::max(0.0f, a[2] - a[0]) * std::max(0.0f, a[3] - a[1]);
    float areaB = std::max(0.0f, b[2] - b[0]) * std::max(0.0f, b[3] - b[1]);
    float denom = areaA + areaB - inter;
    return denom > 1e-6f ? inter / denom : 0.0f;
}

ByteTracker::ByteTracker(float iouThresh, int maxMissedFrames, float emaAlpha)
    : iouThresh_(iouThresh), maxMissedFrames_(maxMissedFrames), emaAlpha_(emaAlpha) {}

void ByteTracker::reset() {
    tracks_.clear();
    nextTrackId_ = 1;
}

TrackState* ByteTracker::findById(uint32_t trackId) {
    for (auto& t : tracks_) {
        if (t.trackId == trackId) return &t;
    }
    return nullptr;
}

std::vector<TrackState>& ByteTracker::update(const std::vector<DetectionQuad>& dets, int64_t nowMs) {
    std::vector<bool> trackMatched(tracks_.size(), false);
    std::vector<bool> detMatched(dets.size(), false);

    // Greedy IoU matching sorted by detection score (dets expected pre-sorted descending)
    for (size_t di = 0; di < dets.size(); ++di) {
        float bestIoU = iouThresh_;
        int bestTi = -1;
        for (size_t ti = 0; ti < tracks_.size(); ++ti) {
            if (trackMatched[ti]) continue;
            float iou = computeIoU(dets[di].boxXyxy, tracks_[ti].boxXyxy);
            if (iou >= bestIoU) {
                bestIoU = iou;
                bestTi = static_cast<int>(ti);
            }
        }
        if (bestTi >= 0) {
            auto& t = tracks_[bestTi];
            trackMatched[bestTi] = true;
            detMatched[di] = true;
            t.framesSinceSeen = 0;
            t.score = dets[di].score;
            t.boxXyxy = dets[di].boxXyxy;
            // EMA smooth all 4 corners to kill detector jitter on Skia overlay
            for (size_t k = 0; k < 8; ++k) {
                t.corners[k] = emaAlpha_ * dets[di].corners[k] + (1.0f - emaAlpha_) * t.corners[k];
            }
            // Retry low-confidence tracks up to 3 times (>= 350 ms apart);
            // retry rejected tracks at most once more (>= 500 ms apart) in case the card came into focus.
            if (t.status == TrackStatus::kLowConfidence && t.reIdAttempts < 3 && (nowMs - t.lastReIdMs) >= 350) {
                t.needsIdentification = true;
            } else if (t.status == TrackStatus::kRejected && t.reIdAttempts < 2 && (nowMs - t.lastReIdMs) >= 500) {
                t.needsIdentification = true;
            }
        }
    }

    // Spawn new tracks for unmatched detections
    for (size_t di = 0; di < dets.size(); ++di) {
        if (detMatched[di]) continue;
        TrackState nt;
        nt.trackId = nextTrackId_++;
        nt.score = dets[di].score;
        nt.boxXyxy = dets[di].boxXyxy;
        nt.corners = dets[di].corners;
        nt.needsIdentification = true;
        nt.status = TrackStatus::kScanning;
        nt.lastReIdMs = 0;
        tracks_.push_back(nt);
    }

    // Age and prune lost tracks
    for (size_t ti = 0; ti < tracks_.size(); ++ti) {
        if (ti < trackMatched.size() && !trackMatched[ti]) {
            tracks_[ti].framesSinceSeen++;
        }
    }
    tracks_.erase(
        std::remove_if(tracks_.begin(), tracks_.end(), [&](const TrackState& t) {
            return t.framesSinceSeen > maxMissedFrames_;
        }),
        tracks_.end()
    );

    // Hard cap active tracks to prevent visual/CPU saturation under noisy frames
    if (tracks_.size() > kMaxActiveTracks) {
        std::sort(tracks_.begin(), tracks_.end(), [](const TrackState& a, const TrackState& b) {
            if (a.framesSinceSeen != b.framesSinceSeen) return a.framesSinceSeen < b.framesSinceSeen;
            return a.score > b.score;
        });
        tracks_.resize(kMaxActiveTracks);
    }

    return tracks_;
}

}  // namespace mtgvision
