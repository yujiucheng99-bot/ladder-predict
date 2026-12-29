package com.example.recognition

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapRegionDecoder
import android.graphics.Color
import android.graphics.ImageDecoder
import android.graphics.Rect
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.util.Log
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

data class SliceWindow(
    val top: Int,
    val bottom: Int
)

/**
 * 超长滚动截图切片器与录屏关键帧抽取工具：
 * 1. 当图片高宽比 > 2.2（如三星 S24+ 滚动截图 1440x12979），使用 BitmapRegionDecoder 按重叠窗口切片，
 *    避免一次性缩放压糊文字或触发 OOM，确保每一期期号、时间与彩球都清晰可辨。
 * 2. 当用户选择录屏视频（mp4/mov/mkv/webm）时，使用系统原生 MediaMetadataRetriever 按间隔抽取去重关键帧。
 */
object MediaSliceHelper {
    private const val TAG = "MediaSliceHelper"
    private const val TALL_ASPECT_THRESHOLD = 2.2f
    private const val TARGET_WIDTH_PX = 1080
    private const val MAX_VIDEO_FRAMES = 36

    /**
     * 计算带重叠区的纵向切片窗口（纯函数，便于 JVM 单元测试）。
     */
    fun computeVerticalSlices(
        srcWidth: Int,
        srcHeight: Int,
        targetSliceAspect: Float = 1.9f,
        overlapRatio: Float = 0.22f
    ): List<SliceWindow> {
        if (srcWidth <= 0 || srcHeight <= 0) return emptyList()
        if (srcHeight.toFloat() / srcWidth.toFloat() <= TALL_ASPECT_THRESHOLD) {
            return listOf(SliceWindow(top = 0, bottom = srcHeight))
        }

        val sliceHeight = (srcWidth * targetSliceAspect).toInt().coerceAtLeast(srcWidth)
        val overlap = (sliceHeight * overlapRatio).toInt().coerceAtLeast(120)
        val step = (sliceHeight - overlap).coerceAtLeast(sliceHeight / 2)

        val slices = mutableListOf<SliceWindow>()
        var top = 0
        while (top < srcHeight) {
            val bottom = min(srcHeight, top + sliceHeight)
            slices.add(SliceWindow(top = top, bottom = bottom))
            if (bottom >= srcHeight) break
            top += step
        }
        return slices
    }

    fun isVideoUri(context: Context, uri: Uri): Boolean {
        val mime = runCatching { context.contentResolver.getType(uri) }.getOrNull().orEmpty()
        if (mime.startsWith("video/", ignoreCase = true)) return true
        val path = uri.toString().lowercase()
        return path.endsWith(".mp4") || path.endsWith(".mov") ||
            path.endsWith(".mkv") || path.endsWith(".webm") ||
            path.endsWith(".3gp") || path.endsWith(".m4v")
    }

    /**
     * 将普通截图或超长滚动截图安全解码为若干清晰软件 Bitmap 切片。
     * 调用方负责对返回的每个 Bitmap 执行 recycle()。
     */
    fun decodeImageSlices(
        context: Context,
        uri: Uri,
        targetWidth: Int = TARGET_WIDTH_PX
    ): List<Bitmap> {
        val resolver = context.contentResolver
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        runCatching {
            resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        }
        val srcWidth = bounds.outWidth
        val srcHeight = bounds.outHeight

        // 如果无法提前获取尺寸或不是长图，走常规软件解码路径
        if (srcWidth <= 0 || srcHeight <= 0 || srcHeight.toFloat() / srcWidth.toFloat() <= TALL_ASPECT_THRESHOLD) {
            return listOfNotNull(decodeSingleSoftwareBitmap(context, uri, targetWidth))
        }

        val slices = computeVerticalSlices(srcWidth, srcHeight)
        val bitmaps = mutableListOf<Bitmap>()

        // 优先使用 BitmapRegionDecoder 逐块流式解码（支持 1440x12979 乃至更长截图而不 OOM）
        val regionSucceeded = runCatching {
            resolver.openInputStream(uri)?.use { inputStream ->
                val decoder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    BitmapRegionDecoder.newInstance(inputStream)
                } else {
                    @Suppress("DEPRECATION")
                    BitmapRegionDecoder.newInstance(inputStream, false)
                } ?: return@use false

                try {
                    var sampleSize = 1
                    while (srcWidth / (sampleSize * 2) >= targetWidth) {
                        sampleSize *= 2
                    }
                    val opts = BitmapFactory.Options().apply {
                        inSampleSize = sampleSize
                        inPreferredConfig = Bitmap.Config.ARGB_8888
                    }
                    for (window in slices) {
                        val rect = Rect(0, window.top, srcWidth, window.bottom)
                        val region = decoder.decodeRegion(rect, opts) ?: continue
                        val normalized = scaleToWidthIfNeeded(region, targetWidth)
                        bitmaps.add(normalized)
                    }
                    bitmaps.isNotEmpty()
                } finally {
                    decoder.recycle()
                }
            } ?: false
        }.getOrElse {
            Log.w(TAG, "BitmapRegionDecoder failed; falling back to full decode + crop", it)
            bitmaps.forEach { b -> b.recycle() }
            bitmaps.clear()
            false
        }

        if (regionSucceeded) return bitmaps

        // 回退方案：整图解码后在内存中按窗口裁剪（保留尽可能高的清晰度）
        val fallbackFull = decodeSingleSoftwareBitmap(context, uri, targetWidth = targetWidth)
            ?: return emptyList()
        return try {
            val cropSlices = computeVerticalSlices(fallbackFull.width, fallbackFull.height)
            if (cropSlices.size == 1) {
                listOf(fallbackFull)
            } else {
                val cropped = cropSlices.mapNotNull { w ->
                    val h = (w.bottom - w.top).coerceAtLeast(1)
                    if (w.top + h <= fallbackFull.height) {
                        Bitmap.createBitmap(fallbackFull, 0, w.top, fallbackFull.width, h)
                    } else null
                }
                fallbackFull.recycle()
                cropped
            }
        } catch (e: Exception) {
            Log.e(TAG, "Fallback slice crop failed", e)
            listOf(fallbackFull)
        }
    }

    /**
     * 从录屏视频中按自适应间隔抽取去重关键帧。
     * 调用方负责 recycle() 每个返回的 Bitmap。
     */
    fun extractVideoKeyframes(
        context: Context,
        uri: Uri,
        targetWidth: Int = TARGET_WIDTH_PX,
        onFrameProgress: ((current: Int, total: Int) -> Unit)? = null
    ): List<Bitmap> {
        val retriever = MediaMetadataRetriever()
        val frames = mutableListOf<Bitmap>()
        var lastSignature: IntArray? = null

        try {
            retriever.setDataSource(context, uri)
            val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull() ?: 0L
            if (durationMs <= 0L) return emptyList()

            val intervalMs = max(900L, durationMs / MAX_VIDEO_FRAMES)
            val timestampsMs = mutableListOf<Long>()
            var t = 0L
            while (t < durationMs && timestampsMs.size < MAX_VIDEO_FRAMES) {
                timestampsMs.add(t)
                t += intervalMs
            }
            if (timestampsMs.lastOrNull() != durationMs - 150L && durationMs > 1200L) {
                timestampsMs.add(max(0L, durationMs - 150L))
            }

            timestampsMs.forEachIndexed { idx, timeMs ->
                onFrameProgress?.invoke(idx + 1, timestampsMs.size)
                val raw = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
                    val srcW = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)
                        ?.toIntOrNull() ?: targetWidth
                    val srcH = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)
                        ?.toIntOrNull() ?: (targetWidth * 2)
                    val scale = if (srcW > targetWidth) targetWidth.toFloat() / srcW else 1f
                    val dstW = max(1, (srcW * scale).toInt())
                    val dstH = max(1, (srcH * scale).toInt())
                    retriever.getScaledFrameAtTime(
                        timeMs * 1000L,
                        MediaMetadataRetriever.OPTION_CLOSEST_SYNC,
                        dstW,
                        dstH
                    )
                } else {
                    retriever.getFrameAtTime(
                        timeMs * 1000L,
                        MediaMetadataRetriever.OPTION_CLOSEST_SYNC
                    )
                } ?: return@forEachIndexed

                val normalized = scaleToWidthIfNeeded(raw, targetWidth)
                val sig = computeFrameSignature(normalized)
                if (lastSignature == null || signatureDiff(lastSignature!!, sig) > 4.5) {
                    frames.add(normalized)
                    lastSignature = sig
                } else {
                    normalized.recycle()
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Video frame extraction failed for uri=$uri", e)
        } finally {
            runCatching { retriever.release() }
        }
        return frames
    }

    /**
     * 流式逐片解码普通截图或超长滚动截图：每片回调处理完毕立即 recycle()，
     * 无论长截图是 1 万像素还是 6 万像素，峰值内存始终只占 1 片（约 9 MB）。
     */
    suspend fun forEachImageSlice(
        context: Context,
        uri: Uri,
        targetWidth: Int = TARGET_WIDTH_PX,
        onSlice: suspend (sliceIndex: Int, totalSlices: Int, bitmap: Bitmap) -> Unit
    ): Boolean {
        val resolver = context.contentResolver
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        runCatching {
            resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        }
        val srcWidth = bounds.outWidth
        val srcHeight = bounds.outHeight

        if (srcWidth <= 0 || srcHeight <= 0 || srcHeight.toFloat() / srcWidth.toFloat() <= TALL_ASPECT_THRESHOLD) {
            val single = decodeSingleSoftwareBitmap(context, uri, targetWidth) ?: return false
            try {
                onSlice(0, 1, single)
            } finally {
                if (!single.isRecycled) single.recycle()
            }
            return true
        }

        val slices = computeVerticalSlices(srcWidth, srcHeight)
        var processedAny = false
        val regionSucceeded = runCatching {
            resolver.openInputStream(uri)?.use { inputStream ->
                val decoder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    BitmapRegionDecoder.newInstance(inputStream)
                } else {
                    @Suppress("DEPRECATION")
                    BitmapRegionDecoder.newInstance(inputStream, false)
                } ?: return@use false

                try {
                    var sampleSize = 1
                    while (srcWidth / (sampleSize * 2) >= targetWidth) {
                        sampleSize *= 2
                    }
                    val opts = BitmapFactory.Options().apply {
                        inSampleSize = sampleSize
                        inPreferredConfig = Bitmap.Config.ARGB_8888
                    }
                    for ((idx, window) in slices.withIndex()) {
                        val rect = Rect(0, window.top, srcWidth, window.bottom)
                        val region = decoder.decodeRegion(rect, opts) ?: continue
                        val normalized = scaleToWidthIfNeeded(region, targetWidth)
                        try {
                            onSlice(idx, slices.size, normalized)
                            processedAny = true
                        } finally {
                            if (!normalized.isRecycled) normalized.recycle()
                        }
                    }
                    processedAny
                } finally {
                    decoder.recycle()
                }
            } ?: false
        }.getOrElse {
            Log.w(TAG, "Streaming BitmapRegionDecoder failed; falling back to full decode + crop", it)
            false
        }

        if (regionSucceeded) return true

        val fallbackFull = decodeSingleSoftwareBitmap(context, uri, targetWidth = targetWidth)
            ?: return false
        try {
            val cropSlices = computeVerticalSlices(fallbackFull.width, fallbackFull.height)
            if (cropSlices.size <= 1) {
                onSlice(0, 1, fallbackFull)
            } else {
                cropSlices.forEachIndexed { idx, w ->
                    val h = (w.bottom - w.top).coerceAtLeast(1)
                    if (w.top + h <= fallbackFull.height) {
                        val tile = Bitmap.createBitmap(fallbackFull, 0, w.top, fallbackFull.width, h)
                        try {
                            onSlice(idx, cropSlices.size, tile)
                        } finally {
                            if (!tile.isRecycled) tile.recycle()
                        }
                    }
                }
            }
            return true
        } catch (e: Exception) {
            Log.e(TAG, "Streaming fallback slice crop failed", e)
            return processedAny
        } finally {
            if (!fallbackFull.isRecycled) fallbackFull.recycle()
        }
    }

    /**
     * 流式从录屏视频抽取去重关键帧，每帧回调处理完毕立即 recycle()，避免长视频内存暴涨。
     */
    suspend fun forEachVideoKeyframe(
        context: Context,
        uri: Uri,
        targetWidth: Int = TARGET_WIDTH_PX,
        onFrame: suspend (frameIndex: Int, totalSampled: Int, bitmap: Bitmap) -> Unit
    ): Boolean {
        val retriever = MediaMetadataRetriever()
        var lastSignature: IntArray? = null
        var handledCount = 0

        try {
            retriever.setDataSource(context, uri)
            val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull() ?: 0L
            if (durationMs <= 0L) return false

            val intervalMs = max(900L, durationMs / MAX_VIDEO_FRAMES)
            val timestampsMs = mutableListOf<Long>()
            var t = 0L
            while (t < durationMs && timestampsMs.size < MAX_VIDEO_FRAMES) {
                timestampsMs.add(t)
                t += intervalMs
            }
            if (timestampsMs.lastOrNull() != durationMs - 150L && durationMs > 1200L) {
                timestampsMs.add(max(0L, durationMs - 150L))
            }

            timestampsMs.forEachIndexed { idx, timeMs ->
                val raw = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
                    val srcW = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)
                        ?.toIntOrNull() ?: targetWidth
                    val srcH = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)
                        ?.toIntOrNull() ?: (targetWidth * 2)
                    val scale = if (srcW > targetWidth) targetWidth.toFloat() / srcW else 1f
                    val dstW = max(1, (srcW * scale).toInt())
                    val dstH = max(1, (srcH * scale).toInt())
                    retriever.getScaledFrameAtTime(
                        timeMs * 1000L,
                        MediaMetadataRetriever.OPTION_CLOSEST_SYNC,
                        dstW,
                        dstH
                    )
                } else {
                    retriever.getFrameAtTime(
                        timeMs * 1000L,
                        MediaMetadataRetriever.OPTION_CLOSEST_SYNC
                    )
                } ?: return@forEachIndexed

                val normalized = scaleToWidthIfNeeded(raw, targetWidth)
                val sig = computeFrameSignature(normalized)
                if (lastSignature == null || signatureDiff(lastSignature!!, sig) > 4.5) {
                    lastSignature = sig
                    try {
                        onFrame(idx, timestampsMs.size, normalized)
                        handledCount++
                    } finally {
                        if (!normalized.isRecycled) normalized.recycle()
                    }
                } else {
                    normalized.recycle()
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Streaming video frame extraction failed for uri=$uri", e)
        } finally {
            runCatching { retriever.release() }
        }
        return handledCount > 0
    }

    private fun decodeSingleSoftwareBitmap(context: Context, uri: Uri, targetWidth: Int): Bitmap? {
        val resolver = context.contentResolver
        return runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                val source = ImageDecoder.createSource(resolver, uri)
                ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                    decoder.isMutableRequired = false
                    if (info.size.width > targetWidth) {
                        val scale = targetWidth.toFloat() / info.size.width
                        val scaledHeight = max(1, (info.size.height * scale).toInt())
                        decoder.setTargetSize(targetWidth, scaledHeight)
                    }
                }
            } else {
                val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
                    ?: return null
                if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null
                var sampleSize = 1
                while (bounds.outWidth / (sampleSize * 2) >= targetWidth) sampleSize *= 2
                val opts = BitmapFactory.Options().apply {
                    inSampleSize = sampleSize
                    inPreferredConfig = Bitmap.Config.ARGB_8888
                }
                resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
            }
        }.getOrNull()
    }

    private fun scaleToWidthIfNeeded(bitmap: Bitmap, targetWidth: Int): Bitmap {
        if (bitmap.width <= targetWidth) return bitmap
        val scale = targetWidth.toFloat() / bitmap.width.toFloat()
        val dstH = max(1, (bitmap.height * scale).toInt())
        val scaled = Bitmap.createScaledBitmap(bitmap, targetWidth, dstH, true)
        if (scaled !== bitmap) bitmap.recycle()
        return scaled
    }

    private fun computeFrameSignature(bitmap: Bitmap): IntArray {
        val grid = 12
        val sig = IntArray(grid * grid)
        var idx = 0
        for (gy in 0 until grid) {
            val y = ((gy + 0.5f) / grid * bitmap.height).toInt().coerceIn(0, bitmap.height - 1)
            for (gx in 0 until grid) {
                val x = ((gx + 0.5f) / grid * bitmap.width).toInt().coerceIn(0, bitmap.width - 1)
                val p = bitmap.getPixel(x, y)
                sig[idx++] = (Color.red(p) * 3 + Color.green(p) * 4 + Color.blue(p)) / 8
            }
        }
        return sig
    }

    private fun signatureDiff(a: IntArray, b: IntArray): Double {
        if (a.size != b.size || a.isEmpty()) return 255.0
        var sum = 0L
        for (i in a.indices) sum += abs(a[i] - b[i])
        return sum.toDouble() / a.size
    }
}
