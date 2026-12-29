package com.example.domain

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.util.Log
import com.example.data.LadderOutcome
import com.example.data.LadderRecord
import com.example.recognition.MediaSliceHelper
import com.google.firebase.Firebase
import com.google.firebase.ai.GenerativeModel
import com.google.firebase.ai.ai
import com.google.firebase.ai.type.QuotaExceededException
import com.google.firebase.ai.type.RequestTimeoutException
import com.google.firebase.ai.type.Schema
import com.google.firebase.ai.type.ServerException
import com.google.firebase.ai.type.ThinkingLevel
import com.google.firebase.ai.type.content
import com.google.firebase.ai.type.generationConfig
import com.google.firebase.ai.type.thinkingConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max

sealed interface CloudAiStatus {
    data object UnavailableRequiresFirebase : CloudAiStatus
    data object Ready : CloudAiStatus
}

data class AiBatchExtractionResult(
    val records: List<LadderRecord>,
    val failedChunkCount: Int,
    val lastErrorMessage: String?
)

interface AiRepository {
    fun getCloudAiStatus(): CloudAiStatus

    suspend fun extractRecordsFromScreenshots(
        uris: List<Uri>,
        onProgress: (processed: Int, total: Int) -> Unit
    ): AiBatchExtractionResult

    suspend fun predictFromFullMemory(
        records: List<LadderRecord>,
        statisticalBaseline: PredictionResult
    ): PredictionResult
}

/**
 * 基于 Firebase AI Logic（Gemini 多模态大模型）的实现：
 * - 主模型：gemini-4-hydrogen (ThinkingLevel.LOW)
 * - 自动容灾降级模型：gemini-3.5-flash-lite (ThinkingLevel.MINIMAL)
 * - 分段超时：主模型 25s -> 备用模型 35s，仅在瞬态超时/429/503/504 时切换，
 *   绝不在 400/401/403/App Check 错误上降级或伪造结果。
 */
class FirebaseAiRepository(
    private val context: Context
) : AiRepository {

    private val extractionSchema = Schema.obj(
        properties = mapOf(
            "records" to Schema.array(
                items = Schema.obj(
                    properties = mapOf(
                        "issueNo" to Schema.string(description = "期号纯数字，例如 202612270493；若无则空字符串"),
                        "dateTime" to Schema.string(description = "完整日期时间，格式 YYYY-MM-DD HH:mm:ss"),
                        "outcome" to Schema.enumeration(
                            values = listOf("BLUE_3", "RED_3", "BLUE_4", "RED_4"),
                            description = "图形结果：蓝球单+右上黑3=BLUE_3；红球双+左上黑3=RED_3；蓝球单+左上黑4=BLUE_4；红球双+右上黑4=RED_4"
                        )
                    )
                ),
                description = "仅从开奖结果历史卡片中提取的记录列表；规则说明页、投注盘口页必须返回空数组"
            )
        )
    )

    private val predictionSchema = Schema.obj(
        properties = mapOf(
            "blue3" to Schema.double(description = "蓝三 预测概率百分比数值（0~100，例如 26.5）"),
            "red3" to Schema.double(description = "红三 预测概率百分比数值（0~100，例如 24.5）"),
            "blue4" to Schema.double(description = "蓝四 预测概率百分比数值（0~100，例如 25.0）"),
            "red4" to Schema.double(description = "红四 预测概率百分比数值（0~100，例如 24.0）")
        )
    )

    private val extractionSystemInstruction = content {
        text(
            """
            你是一个高精度图形开奖记录识别器，专门解析「梯子游戏」的手机截图。
            请严格遵守以下规则：
            1. 提取「开奖结果」历史列表页中的每一张结果卡片（卡片顶部通常左侧为 No.YYYYMMDDXXXX 期号，右侧为 YYYY-MM-DD HH:mm:ss 时间，下方左侧为一个带黑色数字角标的红球或蓝球）。如果截图是裁剪过的开奖历史列表（哪怕只露出部分期号或时间），也要尽力按从上到下顺序提取每张有效结果球。
            2. 严格忽略以下非结果页面，直接返回空数组 records: []：
               - 纯文字规则说明页（包含“规则说明”“双面玩法”“过关组合”“组合一/二/三/四”示例）。
               - 纯投注盘口页（包含“主盘势”“终点X梯子”“立即投注”及赔率 1.96/3.92，且没有开奖历史卡片列表）。
            3. 图形严格映射规则（同时参考颜色、文字“单/双”、黑角标位置与黑角标数字 3/4）：
               - BLUE_3（蓝三）：蓝色圆形「单」，黑色数字「3」角标在右上角。
               - RED_3（红三）：红色圆形「双」，黑色数字「3」角标在左上角。
               - BLUE_4（蓝四）：蓝色圆形「单」，黑色数字「4」角标在左上角。
               - RED_4（红四）：红色圆形「双」，黑色数字「4」角标在右上角。
            4. 按截图里的从上到下顺序提取所有有效记录，确保不要漏掉卡片，也不要编造不存在的期号；若某个日期时间部分被遮挡，留空字符串即可，但务必保留该条 outcome。
            """.trimIndent()
        )
    }

    private val predictionSystemInstruction = content {
        text(
            """
            你是一个严谨的序列概率校准模型。你会收到一个「梯子游戏」本地无限记忆库的全量统计摘要（涵盖全部历史期数、全局分布、近期分布、1~6阶转移特征和最近按时间升序排列的结果序列）。
            请综合所有历史记忆，输出下一期四个图形结果（蓝三、红三、蓝四、红四）的概率百分比数值：blue3, red3, blue4, red4。
            要求：
            - 四个数值均为非负数，且总和尽量精确等于 100.0。
            - 仅按 JSON Schema 返回数值字段，不要输出任何额外说明文本。
            - 注意概率校准应平滑、客观，避免极端 0% 或 100%。
            """.trimIndent()
        )
    }

    private fun createExtractionModel(modelName: String, level: ThinkingLevel): GenerativeModel =
        Firebase.ai.generativeModel(
            modelName = modelName,
            systemInstruction = extractionSystemInstruction,
            generationConfig = generationConfig {
                responseMimeType = "application/json"
                responseSchema = extractionSchema
                maxOutputTokens = 8192
                thinkingConfig = thinkingConfig {
                    thinkingLevel = level
                }
            }
        )

    private fun createPredictionModel(modelName: String, level: ThinkingLevel): GenerativeModel =
        Firebase.ai.generativeModel(
            modelName = modelName,
            systemInstruction = predictionSystemInstruction,
            generationConfig = generationConfig {
                responseMimeType = "application/json"
                responseSchema = predictionSchema
                maxOutputTokens = 4096
                thinkingConfig = thinkingConfig {
                    thinkingLevel = level
                }
            }
        )

    private val primaryExtractionModel by lazy {
        createExtractionModel(modelName = PRIMARY_MODEL, level = ThinkingLevel.LOW)
    }

    private val fallbackExtractionModel by lazy {
        createExtractionModel(modelName = FALLBACK_MODEL, level = ThinkingLevel.MINIMAL)
    }

    private val primaryPredictionModel by lazy {
        createPredictionModel(modelName = PRIMARY_MODEL, level = ThinkingLevel.LOW)
    }

    private val fallbackPredictionModel by lazy {
        createPredictionModel(modelName = FALLBACK_MODEL, level = ThinkingLevel.MINIMAL)
    }

    override fun getCloudAiStatus(): CloudAiStatus = CloudAiStatus.Ready

    override suspend fun extractRecordsFromScreenshots(
        uris: List<Uri>,
        onProgress: (processed: Int, total: Int) -> Unit
    ): AiBatchExtractionResult = withContext(Dispatchers.Default) {
        val collected = LinkedHashMap<String, LadderRecord>()
        var processedSources = 0
        var failedChunks = 0
        var lastError: String? = null
        var abortCloud = false

        for (uri in uris) {
            if (abortCloud) break
            currentCoroutineContext().ensureActive()
            val isVideo = MediaSliceHelper.isVideoUri(context, uri)
            val bitmaps = if (isVideo) {
                MediaSliceHelper.extractVideoKeyframes(context, uri, TARGET_WIDTH_PX)
            } else {
                MediaSliceHelper.decodeImageSlices(context, uri, TARGET_WIDTH_PX)
            }

            try {
                val chunks = bitmaps.chunked(IMAGES_PER_REQUEST)
                for ((chunkIdx, chunkBitmaps) in chunks.withIndex()) {
                    currentCoroutineContext().ensureActive()
                    try {
                        val prompt = content {
                            text("请识别以下 ${chunkBitmaps.size} 张截图/视频帧中的所有有效开奖结果卡片，提取每期的期号、完整日期时间与图形编码（BLUE_3/RED_3/BLUE_4/RED_4）。规则页或投注页请忽略。")
                            chunkBitmaps.forEach { bmp -> image(bmp) }
                        }

                        val rawJson = runWithFallback(
                            primary = primaryExtractionModel,
                            fallback = fallbackExtractionModel
                        ) { model ->
                            val buffer = StringBuilder()
                            model.generateContentStream(prompt).collect { chunk ->
                                buffer.append(chunk.text.orEmpty())
                            }
                            buffer.toString()
                        }

                        if (rawJson.isNotBlank()) {
                            val tag = if (isVideo) "Gemini视频#${chunkIdx + 1}" else "Gemini视觉#${chunkIdx + 1}"
                            val parsed = parseExtractionJson(rawJson, tag)
                            for (record in parsed) {
                                collected[record.recordKey] = record
                            }
                        }
                    } catch (e: TimeoutCancellationException) {
                        Log.e(TAG, "Cloud extraction timed out for chunk $chunkIdx", e)
                        failedChunks++
                        lastError = "云端 AI 识别超时，请稍后重试或减少单次上传数量"
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        Log.e(TAG, "Cloud extraction failed for chunk $chunkIdx", e)
                        failedChunks++
                        lastError = e.localizedMessage ?: "云端 AI 视觉识别失败"
                        if (!isTransientAiFailure(e)) {
                            abortCloud = true
                            break
                        }
                    }
                }
            } finally {
                bitmaps.forEach { bmp ->
                    if (!bmp.isRecycled) bmp.recycle()
                }
                processedSources++
                onProgress(processedSources, uris.size)
            }
        }

        val sorted = collected.values.sortedWith(
            compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo }
        )
        AiBatchExtractionResult(
            records = sorted,
            failedChunkCount = failedChunks,
            lastErrorMessage = lastError
        )
    }

    override suspend fun predictFromFullMemory(
        records: List<LadderRecord>,
        statisticalBaseline: PredictionResult
    ): PredictionResult = withContext(Dispatchers.Default) {
        if (records.isEmpty()) return@withContext statisticalBaseline

        val ordered = records
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .mapNotNull { it.outcome }

        if (ordered.isEmpty()) return@withContext statisticalBaseline

        val counts = IntArray(4)
        for (o in ordered) counts[o.ordinal]++

        val recentSlice = ordered.takeLast(160).joinToString(",") { it.label }
        val baselineSummary = statisticalBaseline.probabilities.joinToString("，") {
            "${it.outcome.label}=${it.formattedPercent}"
        }

        val prompt = buildString {
            appendLine("本地记忆库累计总期数：${ordered.size} 期")
            appendLine("最新期时间：${statisticalBaseline.latestDateTime ?: "未知"}")
            appendLine(
                "全量历史出现次数：蓝三=${counts[0]}，红三=${counts[1]}，蓝四=${counts[2]}，红四=${counts[3]}"
            )
            appendLine("全量 1~6 阶马尔可夫统计基线概率：$baselineSummary")
            appendLine("最近按时间升序排列的结果序列（最多 160 期）：$recentSlice")
            appendLine("请结合全量历史统计特征与最近序列变化，输出下一期四个图形结果的校准概率百分比。")
        }

        val rawJson = runWithFallback(
            primary = primaryPredictionModel,
            fallback = fallbackPredictionModel
        ) { model ->
            val buffer = StringBuilder()
            model.generateContentStream(prompt).collect { chunk ->
                buffer.append(chunk.text.orEmpty())
            }
            buffer.toString()
        }

        if (rawJson.isBlank()) {
            throw IllegalStateException("AI 模型返回内容为空")
        }

        val json = JSONObject(rawJson)
        val rawValues = doubleArrayOf(
            json.optDouble("blue3", 25.0).coerceAtLeast(0.01),
            json.optDouble("red3", 25.0).coerceAtLeast(0.01),
            json.optDouble("blue4", 25.0).coerceAtLeast(0.01),
            json.optDouble("red4", 25.0).coerceAtLeast(0.01)
        )
        val totalSum = rawValues.sum()
        if (totalSum <= 0.0 || totalSum.isNaN()) {
            throw IllegalStateException("AI 模型返回概率异常")
        }

        // 最大余数法确保 4 项概率精确合计 100.0%
        val normalizedTenths = DoubleArray(4) { (rawValues[it] / totalSum) * 1000.0 }
        val floorTenths = IntArray(4) { normalizedTenths[it].toInt() }
        var remainder = 1000 - floorTenths.sum()
        val rankedIdx = (0 until 4).sortedByDescending { normalizedTenths[it] - floorTenths[it] }
        var ptr = 0
        while (remainder > 0) {
            floorTenths[rankedIdx[ptr % 4]] += 1
            remainder--
            ptr++
        }

        val outcomes = LadderOutcome.entries
        val probabilities = outcomes.mapIndexed { idx, outcome ->
            OutcomeProbability(
                outcome = outcome,
                percentTenths = floorTenths[idx],
                fraction = (floorTenths[idx] / 1000f).coerceIn(0f, 1f)
            )
        }
        val top = probabilities.maxBy { it.percentTenths }
        statisticalBaseline.copy(
            probabilities = probabilities,
            topPrediction = top
        )
    }

    private fun parseExtractionJson(rawJson: String, sourceTag: String): List<LadderRecord> {
        val root = JSONObject(rawJson)
        val arr = root.optJSONArray("records") ?: return emptyList()
        val output = mutableListOf<LadderRecord>()
        val fallbackBaseMillis = System.currentTimeMillis() - (arr.length().toLong() * 60_000L)

        for (i in 0 until arr.length()) {
            val obj = arr.optJSONObject(i) ?: continue
            val issueNoRaw = obj.optString("issueNo").trim().filter { it.isDigit() }
            val dateTimeRaw = obj.optString("dateTime").trim()
            val outcomeCode = obj.optString("outcome").trim().uppercase(Locale.US)
            val outcome = LadderOutcome.fromCode(outcomeCode) ?: continue

            val normalizedDt = normalizeDateTime(dateTimeRaw)
            val timestampMillis = normalizedDt?.second
                ?: parseTimestampFromIssueNo(issueNoRaw)
                ?: (fallbackBaseMillis + (arr.length() - i) * 60_000L)
            val displayDt = normalizedDt?.first ?: formatTimestamp(timestampMillis)

            val recordKey = when {
                issueNoRaw.isNotEmpty() -> "NO_$issueNoRaw"
                normalizedDt != null -> "DT_${normalizedDt.first}"
                else -> "SEQ_${sourceTag}_${timestampMillis}_$i"
            }

            output.add(
                LadderRecord(
                    recordKey = recordKey,
                    issueNo = issueNoRaw,
                    dateTimeText = displayDt,
                    timestampMillis = timestampMillis,
                    outcomeCode = outcome.code,
                    sourceTag = sourceTag
                )
            )
        }
        return output
    }

    private fun isTransientAiFailure(e: Exception): Boolean {
        if (e is RequestTimeoutException || e is QuotaExceededException) {
            return true
        }
        if (e is ServerException) {
            val message = e.message.orEmpty().lowercase()
            if ("app check" in message || NON_TRANSIENT_HTTP_STATUS_REGEX.containsMatchIn(message)) {
                return false
            }
            return TRANSIENT_HTTP_STATUS_REGEX.containsMatchIn(message) ||
                TRANSIENT_SERVER_ERROR_PHRASES.any { phrase -> phrase in message }
        }
        return false
    }

    private suspend fun <T> runWithFallback(
        primary: GenerativeModel,
        fallback: GenerativeModel,
        block: suspend (GenerativeModel) -> T
    ): T {
        try {
            return withTimeout(PRIMARY_TIMEOUT_MS) { block(primary) }
        } catch (e: TimeoutCancellationException) {
            currentCoroutineContext().ensureActive()
            Log.w(TAG, "Primary model timed out after ${PRIMARY_TIMEOUT_MS}ms; falling back", e)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            if (!isTransientAiFailure(e)) {
                throw e
            }
            Log.w(TAG, "Primary model hit transient failure; falling back", e)
        }
        return withTimeout(FALLBACK_TIMEOUT_MS) { block(fallback) }
    }

    private fun decodeScaledBitmap(uri: Uri, targetWidth: Int): Bitmap? {
        val resolver = context.contentResolver
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val source = ImageDecoder.createSource(resolver, uri)
            ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                decoder.isMutableRequired = false
                if (info.size.width > MAX_SEND_WIDTH_PX) {
                    val scale = MAX_SEND_WIDTH_PX.toFloat() / info.size.width
                    val scaledHeight = max(1, (info.size.height * scale).toInt())
                    decoder.setTargetSize(MAX_SEND_WIDTH_PX, scaledHeight)
                }
            }
        } else {
            val boundsOptions = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            resolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, boundsOptions)
            } ?: return null

            val srcWidth = boundsOptions.outWidth
            val srcHeight = boundsOptions.outHeight
            if (srcWidth <= 0 || srcHeight <= 0) return null

            var sampleSize = 1
            while (srcWidth / (sampleSize * 2) >= targetWidth) {
                sampleSize *= 2
            }

            val decodeOptions = BitmapFactory.Options().apply {
                inSampleSize = sampleSize
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            val decoded = resolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, decodeOptions)
            } ?: return null

            if (decoded.width > MAX_SEND_WIDTH_PX) {
                val scale = MAX_SEND_WIDTH_PX.toFloat() / decoded.width
                val scaledHeight = max(1, (decoded.height * scale).toInt())
                val resized = Bitmap.createScaledBitmap(decoded, MAX_SEND_WIDTH_PX, scaledHeight, true)
                if (resized !== decoded) decoded.recycle()
                resized
            } else {
                decoded
            }
        }
    }

    private fun normalizeDateTime(raw: String): Pair<String, Long>? {
        val full = DATE_TIME_REGEX.find(raw)
        if (full != null) {
            val y = full.groupValues[1]
            val mo = full.groupValues[2].padStart(2, '0')
            val d = full.groupValues[3].padStart(2, '0')
            val h = full.groupValues[4].padStart(2, '0')
            val mi = full.groupValues[5].padStart(2, '0')
            val s = full.groupValues[6].ifEmpty { "00" }.padStart(2, '0')
            val normalized = "$y-$mo-$d $h:$mi:$s"
            val millis = runCatching {
                val sdf = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)
                sdf.isLenient = false
                sdf.parse(normalized)?.time
            }.getOrNull() ?: return null
            return normalized to millis
        }

        // 支持仅有月-日 时:分(:秒) 或仅 时:分(:秒) 的局部截图时间戳
        val partial = SHORT_DATE_TIME_REGEX.find(raw)
        if (partial != null) {
            val year = SimpleDateFormat("yyyy", Locale.US).format(Date())
            val mo = partial.groupValues[1].padStart(2, '0')
            val d = partial.groupValues[2].padStart(2, '0')
            val h = partial.groupValues[3].padStart(2, '0')
            val mi = partial.groupValues[4].padStart(2, '0')
            val s = partial.groupValues[5].ifEmpty { "00" }.padStart(2, '0')
            val normalized = "$year-$mo-$d $h:$mi:$s"
            val millis = runCatching {
                val sdf = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)
                sdf.isLenient = false
                sdf.parse(normalized)?.time
            }.getOrNull() ?: return null
            return normalized to millis
        }

        return null
    }

    private fun parseTimestampFromIssueNo(issueNo: String): Long? {
        if (issueNo.length < 12) return null
        val datePart = issueNo.take(8)
        val roundPart = issueNo.substring(8, 12).toIntOrNull() ?: return null
        val datePrefix = "${datePart.substring(0, 4)}-${datePart.substring(4, 6)}-${datePart.substring(6, 8)} 00:00:00"
        val baseMillis = runCatching {
            val sdf = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)
            sdf.isLenient = false
            sdf.parse(datePrefix)?.time
        }.getOrNull() ?: return null
        return baseMillis + (roundPart.coerceAtLeast(1) - 1) * 60_000L
    }

    private fun formatTimestamp(millis: Long): String {
        val sdf = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)
        return sdf.format(Date(millis))
    }

    companion object {
        private const val TAG = "FirebaseAiRepository"
        private const val PRIMARY_MODEL = "gemini-4-hydrogen"
        private const val FALLBACK_MODEL = "gemini-3.5-flash-lite"
        private const val PRIMARY_TIMEOUT_MS = 25_000L
        private const val FALLBACK_TIMEOUT_MS = 35_000L
        private const val IMAGES_PER_REQUEST = 2
        private const val TARGET_WIDTH_PX = 1024
        private const val MAX_SEND_WIDTH_PX = 1024

        private val DATE_TIME_REGEX = Regex(
            """(20\d{2})\s*[-/.—–]\s*(\d{1,2})\s*[-/.—–]\s*(\d{1,2})\s+(\d{1,2})\s*:\s*(\d{1,2})(?:\s*:\s*(\d{1,2}))?"""
        )
        private val SHORT_DATE_TIME_REGEX = Regex(
            """\b(\d{1,2})\s*[-/.]\s*(\d{1,2})\s+(\d{1,2})\s*:\s*(\d{1,2})(?:\s*:\s*(\d{1,2}))?"""
        )
        private val TRANSIENT_HTTP_STATUS_REGEX = Regex("\\b(?:429|503|504)\\b")
        private val NON_TRANSIENT_HTTP_STATUS_REGEX = Regex("\\b(?:400|401|403)\\b")
        private val TRANSIENT_SERVER_ERROR_PHRASES = listOf(
            "unavailable",
            "overloaded",
            "high demand",
            "resource exhausted",
            "resource_exhausted",
            "quota",
            "rate limit",
            "too many requests",
            "deadline exceeded"
        )
    }
}
