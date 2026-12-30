#include "LiteRtRunner.hpp"

#include <android/log.h>
#include <algorithm>
#include <cmath>
#include <cstring>

#include "tflite/c/c_api.h"

#define LOG_TAG "MtgLiteRT"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace mtgvision {

struct LiteRtEngine::Impl {
    TfLiteModel* model = nullptr;
    TfLiteInterpreterOptions* options = nullptr;
    TfLiteInterpreter* interpreter = nullptr;

    ~Impl() { reset(); }

    void reset() {
        if (interpreter) {
            TfLiteInterpreterDelete(interpreter);
            interpreter = nullptr;
        }
        if (options) {
            TfLiteInterpreterOptionsDelete(options);
            options = nullptr;
        }
        if (model) {
            TfLiteModelDelete(model);
            model = nullptr;
        }
    }
};

static TensorInfo inspectTensor(const TfLiteTensor* tensor) {
    TensorInfo info;
    if (!tensor) return info;
    info.type = static_cast<int>(TfLiteTensorType(tensor));
    int numDims = TfLiteTensorNumDims(tensor);
    info.numElements = 1;
    for (int i = 0; i < numDims; ++i) {
        int d = TfLiteTensorDim(tensor, i);
        info.dims.push_back(d);
        info.numElements *= static_cast<size_t>(std::max(1, d));
    }
    auto qp = TfLiteTensorQuantizationParams(tensor);
    info.scale = qp.scale;
    info.zeroPoint = qp.zero_point;
    return info;
}

LiteRtEngine::LiteRtEngine() : impl_(std::make_unique<Impl>()) {}
LiteRtEngine::~LiteRtEngine() = default;

void LiteRtEngine::unload() {
    impl_->reset();
    inputInfos_.clear();
    outputInfos_.clear();
    loaded_ = false;
}

bool LiteRtEngine::isInt8Input() const {
    return loaded_ && !inputInfos_.empty() && inputInfos_[0].type == kTfLiteInt8;
}

bool LiteRtEngine::buildInputInt8Lut(std::array<int8_t, 256>& lutOut) const {
    if (!isInt8Input()) return false;
    const auto& inInfo = inputInfos_[0];
    const float invScale = (inInfo.scale > 0.0f) ? (1.0f / inInfo.scale) : 1.0f;
    for (int p = 0; p < 256; ++p) {
        float f = static_cast<float>(p) * (1.0f / 255.0f);
        int32_t q = static_cast<int32_t>(std::nearbyint(f * invScale)) + inInfo.zeroPoint;
        lutOut[static_cast<size_t>(p)] = static_cast<int8_t>(std::clamp(q, -128, 127));
    }
    return true;
}

bool LiteRtEngine::loadModel(const std::string& filePath, int numThreads) {
    unload();
    impl_->model = TfLiteModelCreateFromFile(filePath.c_str());
    if (!impl_->model) {
        LOGE("Failed to load LiteRT model from: %s", filePath.c_str());
        return false;
    }

    impl_->options = TfLiteInterpreterOptionsCreate();
    TfLiteInterpreterOptionsSetNumThreads(impl_->options, std::clamp(numThreads, 1, 6));

    impl_->interpreter = TfLiteInterpreterCreate(impl_->model, impl_->options);
    if (!impl_->interpreter) {
        LOGE("Failed to create TfLiteInterpreter for: %s", filePath.c_str());
        unload();
        return false;
    }

    if (TfLiteInterpreterAllocateTensors(impl_->interpreter) != kTfLiteOk) {
        LOGE("Failed to allocate tensors for: %s", filePath.c_str());
        unload();
        return false;
    }

    int inCount = TfLiteInterpreterGetInputTensorCount(impl_->interpreter);
    for (int i = 0; i < inCount; ++i) {
        inputInfos_.push_back(inspectTensor(TfLiteInterpreterGetInputTensor(impl_->interpreter, i)));
    }

    int outCount = TfLiteInterpreterGetOutputTensorCount(impl_->interpreter);
    size_t maxOutElems = 0;
    for (int i = 0; i < outCount; ++i) {
        TensorInfo oi = inspectTensor(TfLiteInterpreterGetOutputTensor(impl_->interpreter, i));
        maxOutElems = std::max(maxOutElems, oi.numElements);
        outputInfos_.push_back(oi);
    }

    // Pre-allocate scratch buffers once at model load
    if (!inputInfos_.empty()) {
        if (inputInfos_[0].type == kTfLiteInt8) scratchInI8_.resize(inputInfos_[0].numElements);
        if (inputInfos_[0].type == kTfLiteUInt8) scratchInU8_.resize(inputInfos_[0].numElements);
    }
    scratchOutI8_.resize(maxOutElems);
    scratchOutU8_.resize(maxOutElems);

    loaded_ = (inCount > 0 && outCount > 0);
    LOGI("Loaded LiteRT model %s (inType=%d, inScale=%.5f, inZp=%d, outputs=%d, threads=%d)",
         filePath.c_str(),
         inCount > 0 ? inputInfos_[0].type : -1,
         inCount > 0 ? inputInfos_[0].scale : 0.0f,
         inCount > 0 ? inputInfos_[0].zeroPoint : 0,
         outCount, numThreads);
    return loaded_;
}

TensorInfo LiteRtEngine::getInputInfo(size_t index) const {
    return index < inputInfos_.size() ? inputInfos_[index] : TensorInfo{};
}

TensorInfo LiteRtEngine::getOutputInfo(size_t index) const {
    return index < outputInfos_.size() ? outputInfos_[index] : TensorInfo{};
}

bool LiteRtEngine::readOutputs(std::vector<std::vector<float>>& outputsOut) {
    outputsOut.resize(outputInfos_.size());
    for (size_t oi = 0; oi < outputInfos_.size(); ++oi) {
        const TfLiteTensor* outTensor = TfLiteInterpreterGetOutputTensor(impl_->interpreter, static_cast<int>(oi));
        const TensorInfo& oiInfo = outputInfos_[oi];
        auto& dst = outputsOut[oi];
        dst.resize(oiInfo.numElements);

        if (oiInfo.type == kTfLiteFloat32) {
            if (TfLiteTensorCopyToBuffer(outTensor, dst.data(), oiInfo.numElements * sizeof(float)) != kTfLiteOk) {
                return false;
            }
        } else if (oiInfo.type == kTfLiteInt8) {
            if (scratchOutI8_.size() < oiInfo.numElements) scratchOutI8_.resize(oiInfo.numElements);
            if (TfLiteTensorCopyToBuffer(outTensor, scratchOutI8_.data(), oiInfo.numElements) != kTfLiteOk) {
                return false;
            }
            const float scale = oiInfo.scale;
            const float zp = static_cast<float>(oiInfo.zeroPoint);
            const int8_t* src = scratchOutI8_.data();
            float* out = dst.data();
            for (size_t i = 0; i < oiInfo.numElements; ++i) {
                out[i] = (static_cast<float>(src[i]) - zp) * scale;
            }
        } else if (oiInfo.type == kTfLiteUInt8) {
            if (scratchOutU8_.size() < oiInfo.numElements) scratchOutU8_.resize(oiInfo.numElements);
            if (TfLiteTensorCopyToBuffer(outTensor, scratchOutU8_.data(), oiInfo.numElements) != kTfLiteOk) {
                return false;
            }
            const float scale = oiInfo.scale;
            const float zp = static_cast<float>(oiInfo.zeroPoint);
            const uint8_t* src = scratchOutU8_.data();
            float* out = dst.data();
            for (size_t i = 0; i < oiInfo.numElements; ++i) {
                out[i] = (static_cast<float>(src[i]) - zp) * scale;
            }
        } else {
            LOGE("Unsupported output tensor type: %d", oiInfo.type);
            return false;
        }
    }
    return true;
}

bool LiteRtEngine::runInt8(
    const int8_t* inputData,
    size_t inputCountElements,
    std::vector<std::vector<float>>& outputsOut
) {
    if (!loaded_ || !impl_->interpreter || !isInt8Input()) return false;
    const TensorInfo& inInfo = inputInfos_[0];
    if (inputCountElements != inInfo.numElements) {
        LOGE("INT8 input mismatch: got=%zu expected=%zu", inputCountElements, inInfo.numElements);
        return false;
    }

    TfLiteTensor* inTensor = TfLiteInterpreterGetInputTensor(impl_->interpreter, 0);
    if (TfLiteTensorCopyFromBuffer(inTensor, inputData, inputCountElements) != kTfLiteOk) {
        return false;
    }
    if (TfLiteInterpreterInvoke(impl_->interpreter) != kTfLiteOk) {
        LOGE("TfLiteInterpreterInvoke failed (INT8 fast path)");
        return false;
    }
    return readOutputs(outputsOut);
}

bool LiteRtEngine::runFloat(
    const float* inputData,
    size_t inputCountElements,
    std::vector<std::vector<float>>& outputsOut
) {
    if (!loaded_ || !impl_->interpreter) return false;

    TfLiteTensor* inTensor = TfLiteInterpreterGetInputTensor(impl_->interpreter, 0);
    const TensorInfo& inInfo = inputInfos_[0];
    if (!inTensor || inputCountElements != inInfo.numElements) {
        LOGE("Input element count mismatch: got=%zu expected=%zu",
             inputCountElements, inInfo.numElements);
        return false;
    }

    if (inInfo.type == kTfLiteFloat32) {
        if (TfLiteTensorCopyFromBuffer(inTensor, inputData, inputCountElements * sizeof(float)) != kTfLiteOk) {
            return false;
        }
    } else if (inInfo.type == kTfLiteInt8) {
        if (scratchInI8_.size() < inputCountElements) scratchInI8_.resize(inputCountElements);
        const float invScale = (inInfo.scale > 0.0f) ? (1.0f / inInfo.scale) : 1.0f;
        const int32_t zp = inInfo.zeroPoint;
        for (size_t i = 0; i < inputCountElements; ++i) {
            int32_t v = static_cast<int32_t>(std::nearbyint(inputData[i] * invScale)) + zp;
            scratchInI8_[i] = static_cast<int8_t>(std::clamp(v, -128, 127));
        }
        if (TfLiteTensorCopyFromBuffer(inTensor, scratchInI8_.data(), inputCountElements) != kTfLiteOk) {
            return false;
        }
    } else if (inInfo.type == kTfLiteUInt8) {
        if (scratchInU8_.size() < inputCountElements) scratchInU8_.resize(inputCountElements);
        const float invScale = (inInfo.scale > 0.0f) ? (1.0f / inInfo.scale) : 255.0f;
        const int32_t zp = inInfo.zeroPoint;
        for (size_t i = 0; i < inputCountElements; ++i) {
            int32_t v = static_cast<int32_t>(std::nearbyint(inputData[i] * invScale)) + zp;
            scratchInU8_[i] = static_cast<uint8_t>(std::clamp(v, 0, 255));
        }
        if (TfLiteTensorCopyFromBuffer(inTensor, scratchInU8_.data(), inputCountElements) != kTfLiteOk) {
            return false;
        }
    } else {
        LOGE("Unsupported input tensor type: %d", inInfo.type);
        return false;
    }

    if (TfLiteInterpreterInvoke(impl_->interpreter) != kTfLiteOk) {
        LOGE("TfLiteInterpreterInvoke failed");
        return false;
    }
    return readOutputs(outputsOut);
}

}  // namespace mtgvision
