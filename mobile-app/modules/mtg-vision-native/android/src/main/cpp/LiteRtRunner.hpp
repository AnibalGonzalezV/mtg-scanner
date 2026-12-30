#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mtgvision {

struct TensorInfo {
    std::vector<int> dims;
    int type = 0;       // TfLiteType (1=f32, 3=u8, 9=i8)
    float scale = 0.0f;
    int32_t zeroPoint = 0;
    size_t numElements = 0;
};

/**
 * Abstract inference engine interface (ADR-002) allowing seamless swap between
 * LiteRT (.tflite) and ExecuTorch (.pte) without modifying tracking, warp, or UI.
 */
class ICardInferenceEngine {
public:
    virtual ~ICardInferenceEngine() = default;
    virtual bool isLoaded() const = 0;
    virtual size_t inputCount() const = 0;
    virtual size_t outputCount() const = 0;
    virtual TensorInfo getInputInfo(size_t index) const = 0;
    virtual TensorInfo getOutputInfo(size_t index) const = 0;
    virtual bool runFloat(
        const float* inputData,
        size_t inputCountElements,
        std::vector<std::vector<float>>& outputsOut
    ) = 0;
};

class LiteRtEngine final : public ICardInferenceEngine {
public:
    LiteRtEngine();
    ~LiteRtEngine() override;

    LiteRtEngine(const LiteRtEngine&) = delete;
    LiteRtEngine& operator=(const LiteRtEngine&) = delete;

    bool loadModel(const std::string& filePath, int numThreads = 4);
    void unload();

    bool isLoaded() const override { return loaded_; }
    bool isInt8Input() const;
    size_t inputCount() const override { return inputInfos_.size(); }
    size_t outputCount() const override { return outputInfos_.size(); }
    TensorInfo getInputInfo(size_t index) const override;
    TensorInfo getOutputInfo(size_t index) const override;

    /**
     * Precomputes a 256-entry lookup table mapping uint8 RGB [0..255] directly to
     * quantized input int8_t (for (pixel/255.0) / scale + zeroPoint).
     */
    bool buildInputInt8Lut(std::array<int8_t, 256>& lutOut) const;

    /** Fast path: copies pre-quantized int8_t tensor straight into LiteRT (zero float/nearbyint). */
    bool runInt8(
        const int8_t* inputData,
        size_t inputCountElements,
        std::vector<std::vector<float>>& outputsOut
    );

    bool runFloat(
        const float* inputData,
        size_t inputCountElements,
        std::vector<std::vector<float>>& outputsOut
    ) override;

private:
    bool readOutputs(std::vector<std::vector<float>>& outputsOut);

    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
    std::vector<TensorInfo> inputInfos_;
    std::vector<TensorInfo> outputInfos_;
    // Reusable scratch buffers (zero per-frame heap allocations)
    std::vector<int8_t> scratchInI8_;
    std::vector<uint8_t> scratchInU8_;
    std::vector<int8_t> scratchOutI8_;
    std::vector<uint8_t> scratchOutU8_;
};

}  // namespace mtgvision
