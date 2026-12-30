package com.mtgscanner.vision

import java.nio.ByteBuffer

object MtgVisionNativeBridge {
    init {
        System.loadLibrary("tensorflowlite_jni")
        System.loadLibrary("mtgvision")
    }

    external fun nativeInit(
        detectorPath: String,
        embedderPath: String,
        baseIndexPath: String,
        deltaIndexPath: String
    ): Boolean

    external fun nativeResetTracker()

    external fun nativeReloadDeltaIndex(deltaIndexPath: String): Boolean

    external fun nativeSetOcrEnabled(enabled: Boolean)

    external fun nativeGetCornerCropForOcr(trackId: Int): IntArray?

    external fun nativeProcessYuv(
        yBuffer: ByteBuffer, yRowStride: Int,
        uBuffer: ByteBuffer, uRowStride: Int, uPixelStride: Int,
        vBuffer: ByteBuffer, vRowStride: Int, vPixelStride: Int,
        width: Int, height: Int,
        rotationDegrees: Int
    ): FloatArray?

    external fun nativeGetTelemetry(): DoubleArray
}
