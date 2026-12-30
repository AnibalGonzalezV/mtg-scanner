#include "VectorStore.hpp"

#include <android/log.h>
#include <algorithm>
#include <cmath>

#include "usearch/index_dense.hpp"

#define LOG_TAG "MtgUSearch"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace mtgvision {

using DenseIndex = unum::usearch::index_dense_t;

struct VectorStore::IndexHolder {
    DenseIndex index;
    size_t count = 0;
};

void quantizeEmbeddingI8(const float* srcF32, int8_t* dstI8, size_t dim) {
    for (size_t i = 0; i < dim; ++i) {
        float scaled = std::nearbyint(srcF32[i] * kEmbeddingI8Scale);
        dstI8[i] = static_cast<int8_t>(std::clamp(scaled, -127.0f, 127.0f));
    }
}

VectorStore::VectorStore() = default;
VectorStore::~VectorStore() = default;

static std::shared_ptr<VectorStore::IndexHolder> mmapIndex(const std::string& path) {
    auto holder = std::make_shared<VectorStore::IndexHolder>();
    unum::usearch::metric_punned_t metric(
        kEmbeddingDim,
        unum::usearch::metric_kind_t::cos_k,
        unum::usearch::scalar_kind_t::i8_k
    );
    unum::usearch::index_dense_config_t cfg(16, 128, 64);
    auto made = DenseIndex::make(metric, cfg);
    if (!made) {
        LOGE("USearch index make() failed");
        return nullptr;
    }
    holder->index = std::move(made.index);
    auto viewed = holder->index.view(path.c_str());
    if (!viewed) {
        LOGE("USearch view(mmap) failed for %s: %s", path.c_str(), viewed.error.what());
        return nullptr;
    }
    holder->count = holder->index.size();
    LOGI("USearch mmap loaded %s (%zu vectors, ndim=%zu)",
         path.c_str(), holder->count, holder->index.dimensions());
    return holder;
}

bool VectorStore::loadBase(const std::string& path) {
    auto holder = mmapIndex(path);
    if (!holder) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    base_ = std::move(holder);
    return true;
}

bool VectorStore::loadDelta(const std::string& path) {
    auto holder = mmapIndex(path);
    if (!holder) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    delta_ = std::move(holder);
    return true;
}

size_t VectorStore::totalVectors() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return (base_ ? base_->count : 0) + (delta_ ? delta_->count : 0);
}

bool VectorStore::isReady() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return (base_ && base_->count > 0) || (delta_ && delta_->count > 0);
}

std::vector<VectorMatch> VectorStore::searchTopK(const int8_t* queryI8, size_t k) const {
    std::shared_ptr<IndexHolder> baseSnap;
    std::shared_ptr<IndexHolder> deltaSnap;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        baseSnap = base_;
        deltaSnap = delta_;
    }

    std::vector<VectorMatch> results;
    auto collect = [&](const std::shared_ptr<IndexHolder>& h) {
        if (!h || h->count == 0) return;
        size_t actualK = std::min(k, h->count);
        auto searchRes = h->index.search(queryI8, actualK);
        if (!searchRes) return;
        for (size_t i = 0; i < searchRes.size(); ++i) {
            uint64_t rawKey = static_cast<uint64_t>(searchRes[i].member.key);
            float dist = static_cast<float>(searchRes[i].distance);
            VectorMatch vm;
            vm.usearchKey = static_cast<uint32_t>(rawKey);
            vm.cardId = static_cast<uint32_t>(rawKey >> 1);
            vm.faceIndex = static_cast<uint8_t>(rawKey & 1u);
            vm.cosineSim = 1.0f - dist;
            results.push_back(vm);
        }
    };

    collect(baseSnap);
    collect(deltaSnap);

    std::sort(results.begin(), results.end(), [](const VectorMatch& a, const VectorMatch& b) {
        return a.cosineSim > b.cosineSim;
    });
    if (results.size() > k) results.resize(k);
    return results;
}

}  // namespace mtgvision
