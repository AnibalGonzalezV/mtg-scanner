@file:Suppress("UnsafeOptInUsageError")

package com.mtgscanner.vision

import com.mrousavy.camera.frameprocessors.Frame
import com.mrousavy.camera.frameprocessors.FrameProcessorPlugin
import com.mrousavy.camera.frameprocessors.VisionCameraProxy

/**
 * VisionCamera v4 FrameProcessorPlugin invoking the C++ two-lane engine directly on
 * Camera2 YUV_420_888 DirectByteBuffers (ZERO full-frame copy to JS/Worklet!).
 */
class MtgVisionFrameProcessorPlugin(proxy: VisionCameraProxy, options: Map<String, Any>?) :
    FrameProcessorPlugin() {

    override fun callback(frame: Frame, arguments: Map<String, Any>?): Any? {
        val image = frame.imageProxy.image ?: return null
        val planes = image.planes
        if (planes.size < 3) return null

        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]

        val raw = MtgVisionNativeBridge.nativeProcessYuv(
            yPlane.buffer, yPlane.rowStride,
            uPlane.buffer, uPlane.rowStride, uPlane.pixelStride,
            vPlane.buffer, vPlane.rowStride, vPlane.pixelStride,
            image.width, image.height,
            frame.imageProxy.imageInfo.rotationDegrees
        ) ?: return null

        if (raw.size < 5) return null

        val out = HashMap<String, Any>(6)
        out["lane1Ms"] = raw[0].toDouble()
        out["lane2Ms"] = raw[1].toDouble()
        out["ramRssMb"] = raw[2].toDouble()
        out["queueDepth"] = raw[3].toInt()
        out["skipped"] = raw[4] > 0.5f

        val trackCount = (raw.size - 5) / 14
        val tracks = ArrayList<Map<String, Any>>(trackCount)
        var off = 5
        for (i in 0 until trackCount) {
            val t = HashMap<String, Any>(7)
            t["trackId"] = raw[off++].toInt()
            t["cardId"] = raw[off++].toInt()
            t["faceIndex"] = raw[off++].toInt()
            t["status"] = raw[off++].toInt()
            t["score"] = raw[off++].toDouble()
            t["cosineSim"] = raw[off++].toDouble()
            val corners = ArrayList<Double>(8)
            for (k in 0 until 8) {
                corners.add(raw[off++].toDouble())
            }
            t["corners"] = corners
            tracks.add(t)
        }
        out["tracks"] = tracks
        return out
    }
}
