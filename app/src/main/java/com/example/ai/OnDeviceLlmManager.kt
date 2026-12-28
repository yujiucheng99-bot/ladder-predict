package com.example.ai

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import android.util.Log
import com.example.data.LadderRecord
import com.example.domain.PredictionResult
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.SamplerConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

enum class ModelSource(val label: String, val url: String) {
    HF_MIRROR(
        label = "国内镜像（HF-Mirror）",
        url = "https://hf-mirror.com/litert-community/Qwen3-0.6B/resolve/main/Qwen3-0.6B.litertlm"
    ),
    HUGGING_FACE(
        label = "官方源（Hugging Face）",
        url = "https://huggingface.co/litert-community/Qwen3-0.6B/resolve/main/Qwen3-0.6B.litertlm"
    )
}

enum class LlmBackendMode(val label: String) {
    CPU("CPU 模式（稳定）"),
    GPU("GPU 加速（优先）")
}

enum class OnDeviceModelPhase {
    NOT_INSTALLED,
    DOWNLOADING,
    IMPORTING,
    LOADING,
    READY,
    GENERATING,
    ERROR
}

data class OnDeviceLlmState(
    val phase: OnDeviceModelPhase = OnDeviceModelPhase.NOT_INSTALLED,
    val modelFileName: String? = null,
    val modelSizeBytes: Long = 0L,
    val downloadProgressBytes: Long = 0L,
    val downloadTotalBytes: Long = EXPECTED_QWEN3_SIZE_BYTES,
    val activeBackendLabel: String? = null,
    val preferredBackend: LlmBackendMode = LlmBackendMode.CPU,
    val responseText: String = "",
    val lastQuestion: String? = null,
    val errorMessage: String? = null
) {
    val isReadyForInference: Boolean
        get() = phase == OnDeviceModelPhase.READY

    val isBusy: Boolean
        get() = phase == OnDeviceModelPhase.DOWNLOADING ||
            phase == OnDeviceModelPhase.IMPORTING ||
            phase == OnDeviceModelPhase.LOADING ||
            phase == OnDeviceModelPhase.GENERATING

    val hasLocalFile: Boolean
        get() = !modelFileName.isNullOrBlank() && modelSizeBytes > 0L

    val downloadFraction: Float
        get() = if (downloadTotalBytes > 0L) {
            (downloadProgressBytes.toFloat() / downloadTotalBytes.toFloat()).coerceIn(0f, 1f)
        } else {
            0f
        }
}

private const val TAG = "OnDeviceLlmManager"
private const val PREFS_NAME = "on_device_llm_prefs"
private const val KEY_MODEL_FILE = "model_file_name"
private const val KEY_BACKEND = "preferred_backend"
private const val DEFAULT_MODEL_FILE = "Qwen3-0.6B.litertlm"
const val EXPECTED_QWEN3_SIZE_BYTES = 614_230_168L
private const val MIN_IMPORTED_MODEL_BYTES = 50_000_000L

/**
 * 手机端离线大模型管理器（基于官方 LiteRT-LM Kotlin API）。
 * 严格遵循单线程 Executor 生命周期规范：
 * - 所有 initialize / sendMessageAsync / cancelProcess / close 都在同一后台线程执行
 * - 仅在 initialize() 成功后持有 engine，close() 按 conversation -> engine 顺序各执行一次
 * - 模型文件保存在应用私有 filesDir，绝不打进 APK assets
 */
class OnDeviceLlmManager(private val appContext: Context) {

    private val prefs = appContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    private val modelsDir: File = File(appContext.filesDir, "llm_models").apply { mkdirs() }

    private val executor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "litert-lm-owner").apply { isDaemon = true }
    }
    private val llmScope = CoroutineScope(SupervisorJob() + executor.asCoroutineDispatcher())
    private val ioScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val lifecycleMutex = Mutex()
    private val transferCancelled = AtomicBoolean(false)

    private var engine: Engine? = null
    private var conversation: Conversation? = null
    private var transferJob: Job? = null
    private var generatingActive = AtomicBoolean(false)

    private val _state = MutableStateFlow(OnDeviceLlmState())
    val state: StateFlow<OnDeviceLlmState> = _state.asStateFlow()

    init {
        val savedBackend = prefs.getString(KEY_BACKEND, LlmBackendMode.CPU.name)
            ?.let { runCatching { LlmBackendMode.valueOf(it) }.getOrNull() }
            ?: LlmBackendMode.CPU
        val existing = findSavedModelFile()
        if (existing != null) {
            _state.value = OnDeviceLlmState(
                phase = OnDeviceModelPhase.NOT_INSTALLED,
                modelFileName = existing.name,
                modelSizeBytes = existing.length(),
                preferredBackend = savedBackend
            )
            loadModelInternal(existing, savedBackend)
        } else {
            _state.value = OnDeviceLlmState(
                phase = OnDeviceModelPhase.NOT_INSTALLED,
                preferredBackend = savedBackend
            )
        }
    }

    fun setPreferredBackend(mode: LlmBackendMode) {
        prefs.edit().putString(KEY_BACKEND, mode.name).apply()
        _state.update { it.copy(preferredBackend = mode) }
        val existing = findSavedModelFile()
        if (existing != null && !_state.value.isBusy) {
            loadModelInternal(existing, mode, forceReload = true)
        }
    }

    fun downloadQwenModel(source: ModelSource) {
        if (_state.value.isBusy) return
        transferCancelled.set(false)
        transferJob?.cancel()
        transferJob = ioScope.launch {
            val targetFile = File(modelsDir, DEFAULT_MODEL_FILE)
            val partFile = File(modelsDir, "$DEFAULT_MODEL_FILE.part")
            _state.update {
                it.copy(
                    phase = OnDeviceModelPhase.DOWNLOADING,
                    downloadProgressBytes = 0L,
                    downloadTotalBytes = EXPECTED_QWEN3_SIZE_BYTES,
                    errorMessage = null
                )
            }
            try {
                val finalBytes = downloadWithRedirects(
                    urlString = source.url,
                    outputPart = partFile
                ) { downloaded, total ->
                    _state.update {
                        it.copy(
                            downloadProgressBytes = downloaded,
                            downloadTotalBytes = if (total > 0L) total else EXPECTED_QWEN3_SIZE_BYTES
                        )
                    }
                }

                if (transferCancelled.get()) {
                    partFile.delete()
                    restoreIdlePhase()
                    return@launch
                }

                if (finalBytes != EXPECTED_QWEN3_SIZE_BYTES) {
                    partFile.delete()
                    _state.update {
                        it.copy(
                            phase = OnDeviceModelPhase.ERROR,
                            errorMessage = "模型文件大小校验不符（下载 ${formatMb(finalBytes)}，应为 ${formatMb(EXPECTED_QWEN3_SIZE_BYTES)}）。请切换镜像源或本地导入。"
                        )
                    }
                    return@launch
                }

                if (targetFile.exists()) targetFile.delete()
                if (!partFile.renameTo(targetFile)) {
                    partFile.copyTo(targetFile, overwrite = true)
                    partFile.delete()
                }
                cleanOtherModels(keepName = targetFile.name)
                prefs.edit().putString(KEY_MODEL_FILE, targetFile.name).apply()
                _state.update {
                    it.copy(
                        modelFileName = targetFile.name,
                        modelSizeBytes = targetFile.length(),
                        errorMessage = null
                    )
                }
                loadModelInternal(targetFile, _state.value.preferredBackend, forceReload = true)
            } catch (e: CancellationException) {
                partFile.delete()
                restoreIdlePhase()
            } catch (e: Exception) {
                Log.e(TAG, "Model download failed", e)
                partFile.delete()
                _state.update {
                    it.copy(
                        phase = OnDeviceModelPhase.ERROR,
                        errorMessage = "下载失败（${e.localizedMessage ?: "网络异常"}）。可切换「国内镜像 / 官方源」，或在浏览器下载后点「导入本地模型」。"
                    )
                }
            }
        }
    }

    fun importLocalModel(uri: Uri) {
        if (_state.value.isBusy) return
        transferCancelled.set(false)
        transferJob?.cancel()
        transferJob = ioScope.launch {
            val pickedName = resolveDisplayName(uri) ?: "local-model.litertlm"
            val sanitized = pickedName.replace(Regex("[^A-Za-z0-9._-]"), "_")
                .let { if (it.endsWith(".litertlm", ignoreCase = true)) it else "$it.litertlm" }
            val targetFile = File(modelsDir, sanitized)
            val partFile = File(modelsDir, "$sanitized.part")
            val totalHint = resolveFileSize(uri)

            _state.update {
                it.copy(
                    phase = OnDeviceModelPhase.IMPORTING,
                    downloadProgressBytes = 0L,
                    downloadTotalBytes = totalHint.coerceAtLeast(1L),
                    errorMessage = null
                )
            }

            try {
                val inputStream = appContext.contentResolver.openInputStream(uri)
                    ?: throw IllegalStateException("无法读取所选文件")

                var copied = 0L
                inputStream.use { input ->
                    FileOutputStream(partFile).use { output ->
                        val buffer = ByteArray(256 * 1024)
                        var lastUiUpdate = 0L
                        while (true) {
                            if (transferCancelled.get()) break
                            val read = input.read(buffer)
                            if (read <= 0) break
                            output.write(buffer, 0, read)
                            copied += read
                            val now = System.currentTimeMillis()
                            if (now - lastUiUpdate >= 120L) {
                                lastUiUpdate = now
                                _state.update {
                                    it.copy(
                                        downloadProgressBytes = copied,
                                        downloadTotalBytes = if (totalHint > 0L) totalHint else copied
                                    )
                                }
                            }
                        }
                        output.flush()
                    }
                }

                if (transferCancelled.get()) {
                    partFile.delete()
                    restoreIdlePhase()
                    return@launch
                }

                if (copied < MIN_IMPORTED_MODEL_BYTES) {
                    partFile.delete()
                    _state.update {
                        it.copy(
                            phase = OnDeviceModelPhase.ERROR,
                            errorMessage = "所选文件仅 ${formatMb(copied)}，不是有效的 .litertlm 大模型文件（通常 345MB~2.6GB）。"
                        )
                    }
                    return@launch
                }

                if (targetFile.exists()) targetFile.delete()
                if (!partFile.renameTo(targetFile)) {
                    partFile.copyTo(targetFile, overwrite = true)
                    partFile.delete()
                }
                cleanOtherModels(keepName = targetFile.name)
                prefs.edit().putString(KEY_MODEL_FILE, targetFile.name).apply()
                _state.update {
                    it.copy(
                        modelFileName = targetFile.name,
                        modelSizeBytes = targetFile.length(),
                        errorMessage = null
                    )
                }
                loadModelInternal(targetFile, _state.value.preferredBackend, forceReload = true)
            } catch (e: CancellationException) {
                partFile.delete()
                restoreIdlePhase()
            } catch (e: Exception) {
                Log.e(TAG, "Model import failed", e)
                partFile.delete()
                _state.update {
                    it.copy(
                        phase = OnDeviceModelPhase.ERROR,
                        errorMessage = "导入失败：${e.localizedMessage ?: "读取文件异常"}"
                    )
                }
            }
        }
    }

    fun cancelTransferOrGeneration() {
        transferCancelled.set(true)
        transferJob?.cancel()
        if (generatingActive.get()) {
            runCatching { conversation?.cancelProcess() }
        }
    }

    fun deleteModel() {
        cancelTransferOrGeneration()
        llmScope.launch {
            lifecycleMutex.withLock {
                releaseLocked()
                modelsDir.listFiles()?.forEach { it.delete() }
                prefs.edit().remove(KEY_MODEL_FILE).apply()
                _state.update {
                    OnDeviceLlmState(preferredBackend = it.preferredBackend)
                }
            }
        }
    }

    fun reloadExistingModel() {
        val existing = findSavedModelFile() ?: return
        loadModelInternal(existing, _state.value.preferredBackend, forceReload = true)
    }

    fun analyzePrediction(
        prediction: PredictionResult,
        recordsNewestFirst: List<LadderRecord>
    ) {
        val prompt = buildPredictionAnalysisPrompt(prediction, recordsNewestFirst)
        runPrompt(displayQuestion = "分析当前 ${prediction.totalRecords} 期开奖趋势与概率", prompt = prompt, resetSession = true)
    }

    fun askCustomQuestion(
        question: String,
        prediction: PredictionResult,
        recordsNewestFirst: List<LadderRecord>
    ) {
        val trimmed = question.trim()
        if (trimmed.isEmpty()) return
        val prompt = buildCustomQuestionPrompt(trimmed, prediction, recordsNewestFirst)
        runPrompt(displayQuestion = trimmed, prompt = prompt, resetSession = true)
    }

    private fun runPrompt(
        displayQuestion: String,
        prompt: String,
        resetSession: Boolean
    ) {
        llmScope.launch {
            if (_state.value.phase != OnDeviceModelPhase.READY) return@launch
            val currentEngine = engine ?: return@launch
            generatingActive.set(true)
            _state.update {
                it.copy(
                    phase = OnDeviceModelPhase.GENERATING,
                    lastQuestion = displayQuestion,
                    responseText = "",
                    errorMessage = null
                )
            }
            try {
                if (resetSession) {
                    conversation?.close()
                    conversation = null
                    conversation = createConversation(currentEngine)
                }
                val conv = conversation ?: createConversation(currentEngine).also { conversation = it }
                val rawBuffer = StringBuilder()
                conv.sendMessageAsync(prompt).collect { chunk ->
                    rawBuffer.append(chunk.toString())
                    val cleaned = stripThinkingTags(rawBuffer.toString())
                    if (cleaned.isNotEmpty()) {
                        _state.update { it.copy(responseText = cleaned) }
                    }
                }
                val finalCleaned = stripThinkingTags(rawBuffer.toString())
                _state.update {
                    it.copy(
                        phase = OnDeviceModelPhase.READY,
                        responseText = finalCleaned.ifBlank { "模型未返回文本内容，请换个问题重试。" }
                    )
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Local LLM inference failed", e)
                _state.update {
                    it.copy(
                        phase = OnDeviceModelPhase.READY,
                        errorMessage = "本地推理失败：${e.localizedMessage ?: "未知错误"}"
                    )
                }
            } finally {
                generatingActive.set(false)
            }
        }
    }

    private fun loadModelInternal(
        modelFile: File,
        mode: LlmBackendMode,
        forceReload: Boolean = false
    ) {
        llmScope.launch {
            lifecycleMutex.withLock {
                if (!forceReload && engine?.engineConfig?.modelPath == modelFile.absolutePath && _state.value.phase == OnDeviceModelPhase.READY) {
                    return@launch
                }
                releaseLocked()
                _state.update {
                    it.copy(
                        phase = OnDeviceModelPhase.LOADING,
                        modelFileName = modelFile.name,
                        modelSizeBytes = modelFile.length(),
                        errorMessage = null
                    )
                }

                val candidates = if (mode == LlmBackendMode.GPU) {
                    listOf(Backend.GPU() to "GPU", Backend.CPU() to "CPU（回退）")
                } else {
                    listOf(Backend.CPU() to "CPU")
                }

                var lastError: Exception? = null
                for ((backend, label) in candidates) {
                    try {
                        val config = EngineConfig(
                            modelPath = modelFile.absolutePath,
                            backend = backend,
                            cacheDir = appContext.cacheDir.path
                        )
                        val initializedEngine = Engine(config)
                        initializedEngine.initialize()
                        // 仅在 initialize() 成功后才持有实例，避免关闭未初始化的引擎
                        engine = initializedEngine
                        conversation = createConversation(initializedEngine)
                        _state.update {
                            it.copy(
                                phase = OnDeviceModelPhase.READY,
                                activeBackendLabel = label,
                                errorMessage = null
                            )
                        }
                        return@launch
                    } catch (e: Exception) {
                        Log.w(TAG, "Failed to initialize LiteRT-LM with backend $label", e)
                        lastError = e
                        releaseLocked()
                    }
                }

                _state.update {
                    it.copy(
                        phase = OnDeviceModelPhase.ERROR,
                        activeBackendLabel = null,
                        errorMessage = "模型加载失败：${lastError?.localizedMessage ?: "当前设备或模型版本不兼容"}"
                    )
                }
            }
        }
    }

    private fun createConversation(activeEngine: Engine): Conversation {
        return activeEngine.createConversation(
            ConversationConfig(
                systemInstruction = Contents.of(
                    "你是手机本地运行的中文数据分析助手，负责客观解读梯子开奖历史记录。" +
                        "四种结果定义：蓝三(蓝单+3)、红三(红双+3)、蓝四(蓝单+4)、红四(红双+4)。" +
                        "请用简洁、清晰的简体中文直接回答（不超过160字），客观指出统计趋势与连开特征，并提醒开奖基于随机机制仅供参考。" +
                        "严禁提供任何投注或下注建议。"
                ),
                samplerConfig = SamplerConfig(
                    topK = 16,
                    topP = 0.90,
                    temperature = 0.45
                )
            )
        )
    }

    private suspend fun releaseLocked() {
        while (generatingActive.get()) {
            runCatching { conversation?.cancelProcess() }
            delay(80L)
        }
        runCatching { conversation?.close() }
        conversation = null
        runCatching { engine?.close() }
        engine = null
    }

    private fun restoreIdlePhase() {
        val existing = findSavedModelFile()
        if (existing != null) {
            _state.update {
                it.copy(
                    phase = if (engine != null) OnDeviceModelPhase.READY else OnDeviceModelPhase.NOT_INSTALLED,
                    modelFileName = existing.name,
                    modelSizeBytes = existing.length()
                )
            }
        } else {
            _state.update {
                it.copy(
                    phase = OnDeviceModelPhase.NOT_INSTALLED,
                    modelFileName = null,
                    modelSizeBytes = 0L
                )
            }
        }
    }

    private fun findSavedModelFile(): File? {
        val savedName = prefs.getString(KEY_MODEL_FILE, null)
        if (!savedName.isNullOrBlank()) {
            val f = File(modelsDir, savedName)
            if (f.exists() && f.isFile && f.length() >= MIN_IMPORTED_MODEL_BYTES) return f
        }
        return modelsDir.listFiles()
            ?.firstOrNull { it.isFile && it.name.endsWith(".litertlm", ignoreCase = true) && it.length() >= MIN_IMPORTED_MODEL_BYTES }
    }

    private fun cleanOtherModels(keepName: String) {
        modelsDir.listFiles()?.forEach { file ->
            if (file.name != keepName && !file.name.endsWith(".part")) {
                file.delete()
            }
        }
    }

    private suspend fun downloadWithRedirects(
        urlString: String,
        outputPart: File,
        onProgress: (downloaded: Long, total: Long) -> Unit
    ): Long = withContext(Dispatchers.IO) {
        var currentUrl = urlString
        var conn: HttpURLConnection? = null
        var hops = 0
        while (hops < 8) {
            val url = URL(currentUrl)
            val connection = (url.openConnection() as HttpURLConnection).apply {
                connectTimeout = 20_000
                readTimeout = 30_000
                instanceFollowRedirects = false
                setRequestProperty("User-Agent", "LadderPredict-Android/1.0")
            }
            connection.connect()
            val code = connection.responseCode
            if (code in 300..399) {
                val location = connection.getHeaderField("Location")
                connection.disconnect()
                if (location.isNullOrBlank()) {
                    throw IllegalStateException("重定向地址为空 (HTTP $code)")
                }
                currentUrl = URL(url, location).toString()
                hops++
                continue
            }
            if (code !in 200..299) {
                connection.disconnect()
                throw IllegalStateException("HTTP $code")
            }
            conn = connection
            break
        }

        val activeConn = conn ?: throw IllegalStateException("重定向次数过多")
        try {
            val total = activeConn.contentLengthLong.takeIf { it > 0L } ?: EXPECTED_QWEN3_SIZE_BYTES
            var downloaded = 0L
            var lastUiUpdate = 0L
            activeConn.inputStream.use { input ->
                FileOutputStream(outputPart).use { output ->
                    val buffer = ByteArray(128 * 1024)
                    while (true) {
                        if (transferCancelled.get()) break
                        val read = input.read(buffer)
                        if (read <= 0) break
                        output.write(buffer, 0, read)
                        downloaded += read
                        val now = System.currentTimeMillis()
                        if (now - lastUiUpdate >= 120L) {
                            lastUiUpdate = now
                            onProgress(downloaded, total)
                        }
                    }
                    output.flush()
                }
            }
            onProgress(downloaded, total)
            downloaded
        } finally {
            activeConn.disconnect()
        }
    }

    private fun resolveDisplayName(uri: Uri): String? {
        return runCatching {
            appContext.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
                ?.use { cursor ->
                    if (cursor.moveToFirst()) cursor.getString(0) else null
                }
        }.getOrNull()
    }

    private fun resolveFileSize(uri: Uri): Long {
        return runCatching {
            appContext.contentResolver.query(uri, arrayOf(OpenableColumns.SIZE), null, null, null)
                ?.use { cursor ->
                    if (cursor.moveToFirst()) cursor.getLong(0) else 0L
                } ?: 0L
        }.getOrNull() ?: 0L
    }

    private fun buildPredictionAnalysisPrompt(
        prediction: PredictionResult,
        recordsNewestFirst: List<LadderRecord>
    ): String {
        val summary = buildDataSummary(prediction, recordsNewestFirst)
        return """
            $summary
            请用3句话总结当前序列特征（频率偏离、连开或交替情况、回测与25.0%基准对比）及概率分布含义。/no_think
        """.trimIndent()
    }

    private fun buildCustomQuestionPrompt(
        question: String,
        prediction: PredictionResult,
        recordsNewestFirst: List<LadderRecord>
    ): String {
        val summary = buildDataSummary(prediction, recordsNewestFirst)
        return """
            $summary
            用户问题：$question
            请结合以上历史数据进行简明中文解答。/no_think
        """.trimIndent()
    }

    private fun buildDataSummary(
        prediction: PredictionResult,
        recordsNewestFirst: List<LadderRecord>
    ): String {
        val recentChrono = recordsNewestFirst.take(24).reversed()
        val seqText = if (recentChrono.isEmpty()) {
            "暂无记录"
        } else {
            recentChrono.joinToString(" -> ") { r ->
                val shortIssue = r.issueNo.takeLast(4).ifBlank { "?" }
                val label = r.outcome?.label ?: "?"
                "$shortIssue:$label"
            }
        }
        val probsText = prediction.probabilities.joinToString("，") {
            "${it.outcome.label} ${it.formattedPercent}"
        }
        val backtest = prediction.formattedBacktestRate?.let {
            "$it（样本${prediction.backtestSampleCount}期，随机基准25.0%）"
        } ?: "样本不足7期"

        return """
            累计记录：${prediction.totalRecords} 期
            最新预测参考：${prediction.nextIssueNo?.let { "No.$it" } ?: "未知"} ${prediction.nextDateTimeText ?: ""}
            统计概率：$probsText（最高：${prediction.topPrediction.outcome.label} ${prediction.topPrediction.formattedPercent}）
            滚动回测：$backtest
            最近${recentChrono.size}期（按时间从旧到新）：$seqText
        """.trimIndent()
    }

    private fun stripThinkingTags(raw: String): String {
        var text = raw.replace(Regex("<think>[\\s\\S]*?</think>"), "")
        val openIdx = text.indexOf("<think>")
        if (openIdx >= 0) {
            text = text.substring(0, openIdx)
        }
        return text.trim()
    }

    fun close() {
        transferCancelled.set(true)
        transferJob?.cancel()
        ioScope.cancel()
        llmScope.launch {
            lifecycleMutex.withLock { releaseLocked() }
            executor.shutdown()
        }.invokeOnCompletion {
            llmScope.cancel()
        }
    }

    companion object {
        fun formatMb(bytes: Long): String {
            val mb = bytes.toDouble() / (1024.0 * 1024.0)
            return String.format("%.1f MB", mb)
        }
    }
}
