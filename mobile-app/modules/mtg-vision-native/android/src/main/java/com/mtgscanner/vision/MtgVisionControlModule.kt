package com.mtgscanner.vision

import com.facebook.react.bridge.Arguments
import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.ReactContextBaseJavaModule
import com.facebook.react.bridge.ReactMethod

class MtgVisionControlModule(reactContext: ReactApplicationContext) :
    ReactContextBaseJavaModule(reactContext) {

    override fun getName(): String = "MtgVisionControl"

    @ReactMethod
    fun initEngine(
        detectorPath: String,
        embedderPath: String,
        baseIndexPath: String,
        deltaIndexPath: String,
        promise: Promise
    ) {
        try {
            val ok = MtgVisionNativeBridge.nativeInit(
                detectorPath, embedderPath, baseIndexPath, deltaIndexPath
            )
            promise.resolve(ok)
        } catch (t: Throwable) {
            promise.reject("INIT_ERROR", t.message, t)
        }
    }

    @ReactMethod
    fun resetTracker() {
        MtgVisionNativeBridge.nativeResetTracker()
    }

    @ReactMethod
    fun getTelemetry(promise: Promise) {
        try {
            val d = MtgVisionNativeBridge.nativeGetTelemetry()
            val map = Arguments.createMap().apply {
                putBoolean("detectorLoaded", d[0] > 0.5)
                putBoolean("embedderLoaded", d[1] > 0.5)
                putDouble("indexVectors", d[2])
                putDouble("lane1Ms", d[3])
                putDouble("lane2Ms", d[4])
                putDouble("ramRssMb", d[5])
                putInt("queueDepth", d[6].toInt())
                putDouble("framesProcessed", d[7])
                putDouble("cardsIdentified", d[8])
            }
            promise.resolve(map)
        } catch (t: Throwable) {
            promise.reject("TELEMETRY_ERROR", t.message, t)
        }
    }
}
