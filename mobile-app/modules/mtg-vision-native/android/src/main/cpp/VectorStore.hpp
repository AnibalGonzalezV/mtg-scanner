#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace mtgvision {

constexpr size_t kEmbeddingDim = 128;
constexpr float kEmbeddingI8Scale = 127.0f;

struct VectorMatch {
    uint32_t usearchKey = 0;
    uint32_t cardId = 0;     // key >> 1
    uint8_t faceIndex = 0;   // key & 1
    float cosineSim = 0.0f;  // 1.0 - cosine_distance
};

/**
 * Exact symmetric float32 -> int8 quantization matching Python embedder-contract.md:
 *   clip(rint(v * 127.0), -127, 127)
 */
void quantizeEmbeddingI8(const float* srcF32, int8_t* dstI8, size_t dim = kEmbeddingDim);

/**
 * Zero-copy mmap dual USearch v2.26.6 index store (catalog_base + catalog_delta).
 * Thread-safe atomic handle swap allows live delta updates without blocking Lane 2 readers.
 */
class VectorStore {
public:
    VectorStore();
    ~VectorStore();

    bool loadBase(const std::string& path);
    bool loadDelta(const std::string& path);
    size_t totalVectors() const;
    bool isReady() const;

    std::vector<VectorMatch> searchTopK(const int8_t* queryI8, size_t k = 3) const;

    struct IndexHolder;

private:
    mutable std::mutex mutex_;
    std::shared_ptr<IndexHolder> base_;
    std::shared_ptr<IndexHolder> delta_;
};

}  // namespace mtgvision
