package com.mtgscanner.vision

import android.graphics.Bitmap
import com.facebook.react.bridge.Arguments
import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.ReactContextBaseJavaModule
import com.facebook.react.bridge.ReactMethod
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.security.MessageDigest
import java.util.zip.GZIPInputStream

class MtgVisionControlModule(reactContext: ReactApplicationContext) :
    ReactContextBaseJavaModule(reactContext) {

    private val ocrRecognizer by lazy {
        TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
    }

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
    fun reloadDeltaIndex(deltaIndexPath: String, promise: Promise) {
        try {
            promise.resolve(MtgVisionNativeBridge.nativeReloadDeltaIndex(deltaIndexPath))
        } catch (t: Throwable) {
            promise.reject("RELOAD_DELTA_ERROR", t.message, t)
        }
    }

    @ReactMethod
    fun setOcrEnabled(enabled: Boolean) {
        MtgVisionNativeBridge.nativeSetOcrEnabled(enabled)
    }

    /**
     * On-demand bottom-left corner OCR via official Google ML Kit Text Recognition SDK.
     * Runs strictly outside Lane 1 (only when same_art_reprint_count > 1 and OCR toggle is ON).
     */
    @ReactMethod
    fun recognizeCornerOcr(trackId: Int, promise: Promise) {
        try {
            val packed = MtgVisionNativeBridge.nativeGetCornerCropForOcr(trackId)
            if (packed == null || packed.size < 3) {
                promise.resolve(null)
                return
            }
            val w = packed[0]
            val h = packed[1]
            if (w <= 0 || h <= 0 || packed.size < 2 + w * h) {
                promise.resolve(null)
                return
            }
            val pixels = packed.copyOfRange(2, 2 + w * h)
            val bmp = Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888)
            val scaled = Bitmap.createScaledBitmap(bmp, w * 2, h * 2, true)
            val image = InputImage.fromBitmap(scaled, 0)

            ocrRecognizer.process(image)
                .addOnSuccessListener { visionText ->
                    val raw = visionText.text ?: ""
                    val upper = raw.uppercase()
                    // Match common MTG bottom-left footer tokens: e.g. "0245/0299" or "245" and "MH3" / "CMM"
                    val collMatch = Regex("\\b(\\d{1,4}[A-Z]?)\\b").find(upper)
                    val setMatch = Regex("\\b([A-Z0-9]{3,5})\\b")
                        .findAll(upper)
                        .map { it.groupValues[1] }
                        .firstOrNull { token -> token.any { it.isLetter() } && token !in setOf("EN", "JP", "ES", "PT", "DE", "FR", "IT", "WOTC", "LLC", "TM") }

                    val result = Arguments.createMap().apply {
                        putString("rawText", raw)
                        putString("setCode", setMatch ?: "")
                        putString("collectorNumber", collMatch?.groupValues?.get(1) ?: "")
                    }
                    scaled.recycle()
                    bmp.recycle()
                    promise.resolve(result)
                }
                .addOnFailureListener { err ->
                    scaled.recycle()
                    bmp.recycle()
                    promise.reject("OCR_ERROR", err.message, err)
                }
        } catch (t: Throwable) {
            promise.reject("OCR_ERROR", t.message, t)
        }
    }

    /** Streaming SHA-256 helper for AtomicUpdater (zero JS RAM spike). */
    @ReactMethod
    fun sha256File(filePath: String, promise: Promise) {
        Thread {
            try {
                val md = MessageDigest.getInstance("SHA-256")
                val buf = ByteArray(64 * 1024)
                FileInputStream(File(filePath)).use { fis ->
                    BufferedInputStream(fis).use { bis ->
                        while (true) {
                            val n = bis.read(buf)
                            if (n <= 0) break
                            md.update(buf, 0, n)
                        }
                    }
                }
                val hex = md.digest().joinToString("") { "%02x".format(it) }
                promise.resolve(hex)
            } catch (t: Throwable) {
                promise.reject("SHA256_ERROR", t.message, t)
            }
        }.start()
    }

    /** Streaming gunzip helper for AtomicUpdater (writes .tmp then renames atomically). */
    @ReactMethod
    fun gunzipFile(srcGzPath: String, destPath: String, promise: Promise) {
        Thread {
            val destFile = File(destPath)
            val tmpFile = File("$destPath.tmp")
            try {
                destFile.parentFile?.mkdirs()
                var totalBytes = 0L
                val buf = ByteArray(64 * 1024)
                GZIPInputStream(BufferedInputStream(FileInputStream(File(srcGzPath)))).use { gis ->
                    BufferedOutputStream(FileOutputStream(tmpFile)).use { bos ->
                        while (true) {
                            val n = gis.read(buf)
                            if (n <= 0) break
                            bos.write(buf, 0, n)
                            totalBytes += n
                        }
                        bos.flush()
                    }
                }
                if (destFile.exists()) destFile.delete()
                if (!tmpFile.renameTo(destFile)) {
                    throw IllegalStateException("Failed atomic rename to $destPath")
                }
                promise.resolve(totalBytes.toDouble())
            } catch (t: Throwable) {
                tmpFile.delete()
                promise.reject("GUNZIP_ERROR", t.message, t)
            }
        }.start()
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
