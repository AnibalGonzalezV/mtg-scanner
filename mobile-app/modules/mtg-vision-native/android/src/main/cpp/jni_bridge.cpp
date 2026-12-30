#include "MtgVisionEngine.hpp"

#include <jni.h>
#include <memory>
#include <mutex>
#include <string>

using namespace mtgvision;

namespace {
std::mutex gEngineMutex;
std::unique_ptr<MtgVisionEngine> gEngine;

MtgVisionEngine& getEngine() {
    std::lock_guard<std::mutex> lock(gEngineMutex);
    if (!gEngine) {
        gEngine = std::make_unique<MtgVisionEngine>();
    }
    return *gEngine;
}

std::string jstringToStd(JNIEnv* env, jstring jstr) {
    if (!jstr) return "";
    const char* chars = env->GetStringUTFChars(jstr, nullptr);
    std::string s = chars ? chars : "";
    if (chars) env->ReleaseStringUTFChars(jstr, chars);
    return s;
}
}  // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_mtgscanner_vision_MtgVisionNativeBridge_nativeInit(
    JNIEnv* env,
    jobject /*thiz*/,
    jstring detectorPath,
    jstring embedderPath,
    jstring baseIndexPath,
    jstring deltaIndexPath
) {
    return getEngine().initialize(
        jstringToStd(env, detectorPath),
        jstringToStd(env, embedderPath),
        jstringToStd(env, baseIndexPath),
        jstringToStd(env, deltaIndexPath)
    ) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_mtgscanner_vision_MtgVisionNativeBridge_nativeResetTracker(
    JNIEnv* /*env*/,
    jobject /*thiz*/
) {
    getEngine().resetTracker();
}

JNIEXPORT jboolean JNICALL
Java_com_mtgscanner_vision_MtgVisionNativeBridge_nativeReloadDeltaIndex(
    JNIEnv* env,
    jobject /*thiz*/,
    jstring deltaIndexPath
) {
    return getEngine().reloadDeltaIndex(jstringToStd(env, deltaIndexPath)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_mtgscanner_vision_MtgVisionNativeBridge_nativeSetOcrEnabled(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jboolean enabled
) {
    getEngine().setOcrEnabled(enabled == JNI_TRUE);
}

JNIEXPORT jintArray JNICALL
Java_com_mtgscanner_vision_MtgVisionNativeBridge_nativeGetCornerCropForOcr(
    JNIEnv* env,
    jobject /*thiz*/,
    jint trackId
) {
    std::vector<uint8_t> rgba;
    int w = 0, h = 0;
    if (!getEngine().getCornerCropForOcr(static_cast<uint32_t>(trackId), rgba, w, h)) {
        return nullptr;
    }
    const size_t pxCount = static_cast<size_t>(w) * static_cast<size_t>(h);
    std::vector<jint> packed(2 + pxCount);
    packed[0] = w;
    packed[1] = h;
    for (size_t i = 0; i < pxCount; ++i) {
        uint8_t r = rgba[i * 4];
        uint8_t g = rgba[i * 4 + 1];
        uint8_t b = rgba[i * 4 + 2];
        uint8_t a = rgba[i * 4 + 3];
        packed[2 + i] = static_cast<jint>((a << 24) | (r << 16) | (g << 8) | b);
    }
    jintArray out = env->NewIntArray(static_cast<jsize>(packed.size()));
    env->SetIntArrayRegion(out, 0, static_cast<jsize>(packed.size()), packed.data());
    return out;
}

/**
 * Returns compact float array packing telemetry + N tracks (ZERO full-frame copies to JS!):
 *   Header [5]: lane1Ms, lane2Ms, ramRssMb, queueDepth, skippedFlag
 *   Per track [14]: trackId, cardId, faceIndex, status, score, cosineSim, x0,y0, x1,y1, x2,y2, x3,y3
 */
JNIEXPORT jfloatArray JNICALL
Java_com_mtgscanner_vision_MtgVisionNativeBridge_nativeProcessYuv(
    JNIEnv* env,
    jobject /*thiz*/,
    jobject yBuffer, jint yRowStride,
    jobject uBuffer, jint uRowStride, jint uPixelStride,
    jobject vBuffer, jint vRowStride, jint vPixelStride,
    jint width, jint height,
    jint rotationDegrees
) {
    auto* yPtr = static_cast<uint8_t*>(env->GetDirectBufferAddress(yBuffer));
    auto* uPtr = static_cast<uint8_t*>(env->GetDirectBufferAddress(uBuffer));
    auto* vPtr = static_cast<uint8_t*>(env->GetDirectBufferAddress(vBuffer));
    if (!yPtr || !uPtr || !vPtr) {
        return nullptr;
    }

    FrameOutput res = getEngine().processYuvFrame(
        yPtr, yRowStride, uPtr, uRowStride, uPixelStride, vPtr, vRowStride, vPixelStride,
        width, height, rotationDegrees
    );

    const size_t totalFloats = 5 + res.tracks.size() * 14;
    jfloatArray out = env->NewFloatArray(static_cast<jsize>(totalFloats));
    std::vector<float> buf(totalFloats);
    buf[0] = res.lane1Ms;
    buf[1] = res.lane2Ms;
    buf[2] = res.ramRssMb;
    buf[3] = static_cast<float>(res.queueDepth);
    buf[4] = res.skippedFrame ? 1.0f : 0.0f;

    size_t off = 5;
    for (const auto& t : res.tracks) {
        buf[off++] = static_cast<float>(t.trackId);
        buf[off++] = static_cast<float>(t.cardId);
        buf[off++] = static_cast<float>(t.faceIndex);
        buf[off++] = static_cast<float>(t.status);
        buf[off++] = t.score;
        buf[off++] = t.cosineSim;
        for (int k = 0; k < 8; ++k) buf[off++] = t.cornersNorm[k];
    }

    env->SetFloatArrayRegion(out, 0, static_cast<jsize>(totalFloats), buf.data());
    return out;
}

JNIEXPORT jdoubleArray JNICALL
Java_com_mtgscanner_vision_MtgVisionNativeBridge_nativeGetTelemetry(
    JNIEnv* env,
    jobject /*thiz*/
) {
    TelemetrySnapshot t = getEngine().getTelemetry();
    jdouble data[9] = {
        t.detectorLoaded ? 1.0 : 0.0,
        t.embedderLoaded ? 1.0 : 0.0,
        static_cast<double>(t.indexVectors),
        t.lane1Ms,
        t.lane2Ms,
        t.ramRssMb,
        static_cast<double>(t.queueDepth),
        static_cast<double>(t.framesProcessed),
        static_cast<double>(t.cardsIdentified)
    };
    jdoubleArray out = env->NewDoubleArray(9);
    env->SetDoubleArrayRegion(out, 0, 9, data);
    return out;
}

}  // extern "C"
