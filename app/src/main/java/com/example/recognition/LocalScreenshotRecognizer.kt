package com.example.recognition

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.ImageDecoder
import android.graphics.Rect
import android.net.Uri
import android.os.Build
import android.util.Log
import com.example.data.LadderOutcome
import com.example.data.LadderRecord
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.Text
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

data class LocalParseReport(
    val records: List<LadderRecord>,
    val failedImageCount: Int,
    val skippedNonHistoryCount: Int
)

private data class CardAnchor(
    val topY: Int,
    val bottomY: Int,
    val centerY: Int,
    val issueNo: String?,
    val dateTimeText: String?,
    val timestampMillis: Long?
)

/**
 * 真实本地离线截图识别器（ML Kit OCR + HSV 色彩分割 + 黑色角标位置几何判定）。
 * 当侧载 APK 未获云端 App Check 授权或离线时，作为透明标注的真实本地识别通道运行。
 */
class LocalScreenshotRecognizer(private val context: Context) {

    private val recognizer by lazy {
        TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
    }

    suspend fun parseBatch(
        uris: List<Uri>,
        onProgress: (processed: Int, total: Int) -> Unit
    ): LocalParseReport = withContext(Dispatchers.Default) {
        val collected = LinkedHashMap<String, LadderRecord>()
        var failedImages = 0
        var skippedNonHistory = 0

        uris.forEachIndexed { index, uri ->
            onProgress(index + 1, uris.size)
            try {
                val parsed = parseSingle(uri, index)
                if (parsed.isEmpty()) {
                    skippedNonHistory++
                } else {
                    for (record in parsed) {
                        collected[record.recordKey] = record
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Local parse failed for uri=$uri", e)
                failedImages++
            }
        }

        val sorted = collected.values.sortedWith(
            compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo }
        )
        LocalParseReport(
            records = sorted,
            failedImageCount = failedImages,
            skippedNonHistoryCount = skippedNonHistory
        )
    }

    fun close() {
        runCatching { recognizer.close() }
    }

    /**
     * 供实时屏幕读取服务（MediaProjection）直接复用，对单帧 Bitmap 执行 OCR 与彩球识别。
     * 调用方负责管理传入 bitmap 的回收生命周期。
     */
    suspend fun parseBitmap(bitmap: Bitmap, sourceTag: String): List<LadderRecord> =
        withContext(Dispatchers.Default) {
            if (bitmap.isRecycled || bitmap.width <= 16 || bitmap.height <= 16) {
                return@withContext emptyList()
            }
            val visionText = recognizeText(bitmap)
            extractRecordsFromBitmap(bitmap, visionText, sourceTag)
        }

    private suspend fun parseSingle(uri: Uri, batchIndex: Int): List<LadderRecord> {
        val isVideo = MediaSliceHelper.isVideoUri(context, uri)
        val tagPrefix = if (isVideo) "录屏识别#${batchIndex + 1}" else "本地识别#${batchIndex + 1}"
        val collected = LinkedHashMap<String, LadderRecord>()

        val ok = if (isVideo) {
            MediaSliceHelper.forEachVideoKeyframe(context, uri, TARGET_WIDTH_PX) { idx, total, bitmap ->
                val visionText = recognizeText(bitmap)
                val label = if (total > 1) "$tagPrefix-${idx + 1}" else tagPrefix
                val extracted = extractRecordsFromBitmap(bitmap, visionText, label)
                for (rec in extracted) {
                    collected[rec.recordKey] = rec
                }
            }
        } else {
            MediaSliceHelper.forEachImageSlice(context, uri, TARGET_WIDTH_PX) { idx, total, bitmap ->
                val visionText = recognizeText(bitmap)
                val label = if (total > 1) "$tagPrefix-${idx + 1}" else tagPrefix
                val extracted = extractRecordsFromBitmap(bitmap, visionText, label)
                for (rec in extracted) {
                    collected[rec.recordKey] = rec
                }
            }
        }

        return if (ok) collected.values.toList() else emptyList()
    }

    private suspend fun recognizeText(bitmap: Bitmap): Text =
        suspendCancellableCoroutine { cont ->
            val inputImage = InputImage.fromBitmap(bitmap, 0)
            recognizer.process(inputImage)
                .addOnSuccessListener { result ->
                    if (cont.isActive) cont.resume(result)
                }
                .addOnFailureListener { error ->
                    if (cont.isActive) cont.resumeWithException(error)
                }
        }

    private fun extractRecordsFromBitmap(
        bitmap: Bitmap,
        visionText: Text,
        sourceTag: String
    ): List<LadderRecord> {
        val lines = visionText.textBlocks.flatMap { it.lines }
        if (lines.isEmpty()) return emptyList()

        val allText = visionText.text
        val hasTimestampAnywhere = DATE_TIME_REGEX.containsMatchIn(allText)
        val hasIssueAnywhere = ISSUE_REGEX.containsMatchIn(allText) || PLAIN_ISSUE_REGEX.containsMatchIn(allText)
        if (!hasTimestampAnywhere && !hasIssueAnywhere) return emptyList()

        val looksLikeBettingPage = !hasTimestampAnywhere &&
            (allText.contains("1.96") || allText.contains("3.92"))
        if (looksLikeBettingPage) return emptyList()

        val anchors = buildCardAnchors(lines, bitmap.height)
        if (anchors.isEmpty()) return emptyList()

        val results = mutableListOf<LadderRecord>()
        val scanMaxX = (bitmap.width * 0.45f).toInt().coerceIn(80, bitmap.width)

        for (i in anchors.indices) {
            val anchor = anchors[i]
            val roiTop = (anchor.bottomY + (bitmap.height * 0.004f).toInt())
                .coerceIn(0, bitmap.height - 1)
            val nextTop = if (i + 1 < anchors.size) {
                anchors[i + 1].topY - (bitmap.height * 0.01f).toInt()
            } else {
                min(bitmap.height, anchor.bottomY + (bitmap.height * 0.16f).toInt())
            }
            val roiBottom = nextTop.coerceIn(roiTop + 1, bitmap.height)
            if (roiBottom - roiTop < (bitmap.height * 0.025f).toInt()) continue

            val roiRect = Rect(0, roiTop, scanMaxX, roiBottom)
            val outcome = detectOutcomeInCardRoi(bitmap, roiRect, lines) ?: continue

            val issueNo = anchor.issueNo.orEmpty()
            val dateTimeText = anchor.dateTimeText.orEmpty()
            val timestampMillis = anchor.timestampMillis
                ?: parseTimestampFromIssueNo(issueNo)
                ?: continue

            val recordKey = when {
                issueNo.isNotBlank() -> "NO_$issueNo"
                dateTimeText.isNotBlank() -> "DT_$dateTimeText"
                else -> "TS_$timestampMillis"
            }
            results.add(
                LadderRecord(
                    recordKey = recordKey,
                    issueNo = issueNo,
                    dateTimeText = if (dateTimeText.isNotBlank()) dateTimeText else formatTimestamp(timestampMillis),
                    timestampMillis = timestampMillis,
                    outcomeCode = outcome.code,
                    sourceTag = sourceTag
                )
            )
        }
        return results
    }

    private fun buildCardAnchors(lines: List<Text.Line>, imageHeight: Int): List<CardAnchor> {
        val rawAnchors = mutableListOf<CardAnchor>()
        for (line in lines) {
            val box = line.boundingBox ?: continue
            val text = line.text.trim()
            val issueMatch = extractIssueNo(text)
            val dtMatch = extractDateTime(text)
            if (issueMatch == null && dtMatch == null) continue
            rawAnchors.add(
                CardAnchor(
                    topY = box.top,
                    bottomY = box.bottom,
                    centerY = box.centerY(),
                    issueNo = issueMatch,
                    dateTimeText = dtMatch?.first,
                    timestampMillis = dtMatch?.second
                )
            )
        }
        if (rawAnchors.isEmpty()) return emptyList()

        val sorted = rawAnchors.sortedBy { it.centerY }
        val mergeThreshold = max(18, (imageHeight * 0.022f).toInt())
        val merged = mutableListOf<CardAnchor>()

        for (item in sorted) {
            val last = merged.lastOrNull()
            if (last != null && abs(item.centerY - last.centerY) <= mergeThreshold) {
                merged[merged.lastIndex] = CardAnchor(
                    topY = min(last.topY, item.topY),
                    bottomY = max(last.bottomY, item.bottomY),
                    centerY = (last.centerY + item.centerY) / 2,
                    issueNo = last.issueNo ?: item.issueNo,
                    dateTimeText = last.dateTimeText ?: item.dateTimeText,
                    timestampMillis = last.timestampMillis ?: item.timestampMillis
                )
            } else {
                merged.add(item)
            }
        }
        return merged.filter { it.issueNo != null || it.timestampMillis != null }
    }

    private fun detectOutcomeInCardRoi(
        bitmap: Bitmap,
        roi: Rect,
        allLines: List<Text.Line>
    ): LadderOutcome? {
        val width = roi.width()
        val height = roi.height()
        if (width <= 12 || height <= 12) return null

        val pixels = IntArray(width * height)
        bitmap.getPixels(pixels, 0, width, roi.left, roi.top, width, height)

        val hsv = FloatArray(3)
        var blueCount = 0
        var blueSumX = 0L
        var blueSumY = 0L
        var blueMinX = width
        var blueMaxX = 0
        var blueMinY = height
        var blueMaxY = 0

        var redCount = 0
        var redSumX = 0L
        var redSumY = 0L
        var redMinX = width
        var redMaxX = 0
        var redMinY = height
        var redMaxY = 0

        for (y in 0 until height) {
            val rowOffset = y * width
            for (x in 0 until width) {
                val color = pixels[rowOffset + x]
                Color.colorToHSV(color, hsv)
                val hue = hsv[0]
                val sat = hsv[1]
                val value = hsv[2]
                if (sat >= 0.45f && value >= 0.45f) {
                    if (hue in 192f..240f) {
                        blueCount++
                        blueSumX += x
                        blueSumY += y
                        if (x < blueMinX) blueMinX = x
                        if (x > blueMaxX) blueMaxX = x
                        if (y < blueMinY) blueMinY = y
                        if (y > blueMaxY) blueMaxY = y
                    } else if (hue <= 22f || hue >= 338f) {
                        redCount++
                        redSumX += x
                        redSumY += y
                        if (x < redMinX) redMinX = x
                        if (x > redMaxX) redMaxX = x
                        if (y < redMinY) redMinY = y
                        if (y > redMaxY) redMaxY = y
                    }
                }
            }
        }

        val minBallPixels = max(120, (width * height * 0.012f).toInt())
        val isBlue: Boolean
        val cx: Float
        val cy: Float
        val radius: Float
        val bMinY: Int

        if (blueCount >= redCount && blueCount >= minBallPixels) {
            isBlue = true
            cx = blueSumX.toFloat() / blueCount
            cy = blueSumY.toFloat() / blueCount
            radius = max((blueMaxX - blueMinX + 1).toFloat(), (blueMaxY - blueMinY + 1).toFloat()) * 0.5f
            bMinY = blueMinY
        } else if (redCount > blueCount && redCount >= minBallPixels) {
            isBlue = false
            cx = redSumX.toFloat() / redCount
            cy = redSumY.toFloat() / redCount
            radius = max((redMaxX - redMinX + 1).toFloat(), (redMaxY - redMinY + 1).toFloat()) * 0.5f
            bMinY = redMinY
        } else {
            return null
        }

        val searchTop = max(0, (bMinY - radius * 0.35f).toInt())
        val searchBottom = min(height - 1, (cy + radius * 0.10f).toInt())
        val searchLeft = max(0, (cx - radius * 1.45f).toInt())
        val searchRight = min(width - 1, (cx + radius * 1.45f).toInt())

        var leftDarkCount = 0
        var rightDarkCount = 0

        for (y in searchTop..searchBottom) {
            val rowOffset = y * width
            for (x in searchLeft..searchRight) {
                Color.colorToHSV(pixels[rowOffset + x], hsv)
                if (hsv[2] <= 0.30f && hsv[1] <= 0.65f) {
                    if (x < cx) leftDarkCount++ else rightDarkCount++
                }
            }
        }

        if (leftDarkCount + rightDarkCount >= 12) {
            return LadderOutcome.fromGeometry(
                isBlue = isBlue,
                isBadgeOnLeft = leftDarkCount > rightDarkCount
            )
        }

        val digit = allLines.firstNotNullOfOrNull { line ->
            val box = line.boundingBox ?: return@firstNotNullOfOrNull null
            if (!Rect.intersects(box, roi)) return@firstNotNullOfOrNull null
            when (line.text.trim()) {
                "3" -> 3
                "4" -> 4
                else -> null
            }
        }
        return digit?.let { LadderOutcome.fromColorAndNumber(isBlue = isBlue, number = it) }
    }

    private fun extractIssueNo(text: String): String? {
        return ISSUE_REGEX.find(text)?.groupValues?.get(1)
            ?: PLAIN_ISSUE_REGEX.find(text)?.groupValues?.get(1)
    }

    private fun extractDateTime(text: String): Pair<String, Long>? {
        val match = DATE_TIME_REGEX.find(text) ?: return null
        val y = match.groupValues[1]
        val mo = match.groupValues[2].padStart(2, '0')
        val d = match.groupValues[3].padStart(2, '0')
        val h = match.groupValues[4].padStart(2, '0')
        val mi = match.groupValues[5].padStart(2, '0')
        val s = match.groupValues[6].ifEmpty { "00" }.padStart(2, '0')
        val normalized = "$y-$mo-$d $h:$mi:$s"
        val millis = parseDateTimeMillis(normalized) ?: return null
        return normalized to millis
    }

    private fun parseDateTimeMillis(normalized: String): Long? = runCatching {
        val sdf = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)
        sdf.isLenient = false
        sdf.parse(normalized)?.time
    }.getOrNull()

    private fun parseTimestampFromIssueNo(issueNo: String): Long? {
        if (issueNo.length < 12) return null
        val datePart = issueNo.take(8)
        val roundPart = issueNo.substring(8, 12).toIntOrNull() ?: return null
        val datePrefix = "${datePart.substring(0, 4)}-${datePart.substring(4, 6)}-${datePart.substring(6, 8)} 00:00:00"
        val baseMillis = parseDateTimeMillis(datePrefix) ?: return null
        return baseMillis + (roundPart.coerceAtLeast(1) - 1) * 60_000L
    }

    private fun formatTimestamp(millis: Long): String {
        val sdf = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)
        return sdf.format(Date(millis))
    }

    private fun decodeSoftwareBitmap(uri: Uri, targetWidth: Int): Bitmap? {
        val resolver = context.contentResolver
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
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
            val boundsOptions = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, boundsOptions) }
                ?: return null
            val srcWidth = boundsOptions.outWidth
            val srcHeight = boundsOptions.outHeight
            if (srcWidth <= 0 || srcHeight <= 0) return null
            var sampleSize = 1
            while (srcWidth / (sampleSize * 2) >= targetWidth) sampleSize *= 2
            val decodeOptions = BitmapFactory.Options().apply {
                inSampleSize = sampleSize
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, decodeOptions) }
        }
    }

    companion object {
        private const val TAG = "LocalScreenshotParser"
        private const val TARGET_WIDTH_PX = 1080
        private val ISSUE_REGEX = Regex("""N[oO0]\.?\s*(\d{10,14})""")
        private val PLAIN_ISSUE_REGEX = Regex("""\b(20\d{10,12})\b""")
        private val DATE_TIME_REGEX = Regex(
            """(20\d{2})\s*[-/.—–年]\s*(\d{1,2})\s*[-/.—–月]\s*(\d{1,2})\s*日?\s*(\d{1,2})\s*[:：]\s*(\d{1,2})(?:\s*[:：]\s*(\d{1,2}))?"""
        )
    }
}
