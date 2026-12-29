package com.example.ui

import android.app.Application
import android.content.Intent
import android.net.Uri
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.R
import com.example.ai.BrainTrainingOutcome
import com.example.ai.EnsembleSnapshot
import com.example.ai.LlmBackendMode
import com.example.ai.ModelSource
import com.example.ai.NeuralBrainSnapshot
import com.example.ai.NeuralEnsembleManager
import com.example.ai.OnDeviceLlmManager
import com.example.ai.OnDeviceLlmState
import com.example.capture.LiveCaptureState
import com.example.capture.ScreenCaptureService
import com.example.data.LadderDatabase
import com.example.data.LadderOutcome
import com.example.data.LadderRecord
import com.example.data.LadderRepository
import com.example.domain.AiRepository
import com.example.domain.BacktestLabReport
import com.example.domain.FirebaseAiRepository
import com.example.domain.LadderPrototypeAnalyzer
import com.example.domain.LadderPrototypeReport
import com.example.domain.PredictionEngine
import com.example.domain.PredictionResult
import com.example.domain.RngDiagnosticsEngine
import com.example.domain.RngDiagnosticsReport
import com.example.recognition.LocalScreenshotRecognizer
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

enum class AppTab {
    PREDICT,
    HISTORY,
    LOCAL_AI
}

enum class ActiveEngine {
    NEURAL_BRAIN,
    LOCAL_ADAPTIVE,
    CLOUD_GEMINI
}

data class MainUiState(
    val activeTab: AppTab = AppTab.PREDICT,
    val prediction: PredictionResult = PredictionEngine.predict(emptyList()),
    val recordsNewestFirst: List<LadderRecord> = emptyList(),
    val activeEngine: ActiveEngine = ActiveEngine.NEURAL_BRAIN,
    val useNeuralPrediction: Boolean = true,
    val lastCloudError: String? = null,
    val isProcessing: Boolean = false,
    val processedCount: Int = 0,
    val totalToProcess: Int = 0,
    val statusMessage: String? = null,
    val isErrorStatus: Boolean = false,
    val isBrainTraining: Boolean = false,
    val brainTrainEpochCurrent: Int = 0,
    val brainTrainEpochTotal: Int = 0,
    val brainTrainLiveLoss: Float? = null
)

private data class MemoryPipelineResult(
    val prediction: PredictionResult,
    val recordsNewestFirst: List<LadderRecord>,
    val ensembleSnapshot: EnsembleSnapshot,
    val labReport: BacktestLabReport?,
    val rngDiagnostics: RngDiagnosticsReport?,
    val prototypeReport: LadderPrototypeReport?
)

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val database = LadderDatabase.getInstance(application)
    private val repository = LadderRepository(database.ladderRecordDao())
    private val aiRepository: AiRepository = FirebaseAiRepository(application)
    private val localRecognizer = LocalScreenshotRecognizer(application)
    private val onDeviceLlm = OnDeviceLlmManager(application)
    private val ensembleManager = NeuralEnsembleManager(application.filesDir)

    private val _uiState = MutableStateFlow(MainUiState())
    val uiState: StateFlow<MainUiState> = _uiState.asStateFlow()
    val llmState: StateFlow<OnDeviceLlmState> = onDeviceLlm.state
    private val _ensembleSnapshot = MutableStateFlow(ensembleManager.getSnapshot())
    val ensembleSnapshot: StateFlow<EnsembleSnapshot> = _ensembleSnapshot.asStateFlow()
    private val _brainSnapshot = MutableStateFlow(_ensembleSnapshot.value.primarySnapshot)
    val brainSnapshot: StateFlow<NeuralBrainSnapshot> = _brainSnapshot.asStateFlow()
    private val _backtestReport = MutableStateFlow<BacktestLabReport?>(null)
    val backtestReport: StateFlow<BacktestLabReport?> = _backtestReport.asStateFlow()
    private val _rngDiagnostics = MutableStateFlow<RngDiagnosticsReport?>(null)
    val rngDiagnostics: StateFlow<RngDiagnosticsReport?> = _rngDiagnostics.asStateFlow()
    private val _prototypeReport = MutableStateFlow<LadderPrototypeReport?>(null)
    val prototypeReport: StateFlow<LadderPrototypeReport?> = _prototypeReport.asStateFlow()
    val liveCaptureState: StateFlow<LiveCaptureState> = ScreenCaptureService.state

    init {
        viewModelScope.launch {
            ScreenCaptureService.state.collect { capture ->
                if (capture.sessionAddedCount > 0) {
                    val allSaved = repository.allRecordsChronological.first()
                    ensembleManager.reloadAllFromDisk()
                    val snap = ensembleManager.getSnapshot()
                    _ensembleSnapshot.value = snap
                    _brainSnapshot.value = snap.primarySnapshot
                    if (_uiState.value.useNeuralPrediction && allSaved.isNotEmpty()) {
                        val pred = kotlinx.coroutines.withContext(Dispatchers.Default) {
                            ensembleManager.predictWithEnsemble(allSaved)
                        }
                        _uiState.update { it.copy(prediction = pred) }
                    }
                }
            }
        }
        viewModelScope.launch {
            repository.allRecordsChronological
                .map { records ->
                    val predictionResult = if (_uiState.value.useNeuralPrediction && records.isNotEmpty()) {
                        ensembleManager.predictWithEnsemble(records)
                    } else {
                        PredictionEngine.predict(records)
                    }
                    val newestFirst = records.sortedWith(
                        compareByDescending<LadderRecord> { it.timestampMillis }
                            .thenByDescending { it.issueNo }
                    )
                    val labReport = PredictionEngine.computeBacktestReport(records)
                    val diagReport = RngDiagnosticsEngine.analyze(records)
                    val protoReport = LadderPrototypeAnalyzer.analyze(records)
                    MemoryPipelineResult(
                        prediction = predictionResult,
                        recordsNewestFirst = newestFirst,
                        ensembleSnapshot = ensembleManager.getSnapshot(),
                        labReport = labReport,
                        rngDiagnostics = diagReport,
                        prototypeReport = protoReport
                    )
                }
                .flowOn(Dispatchers.Default)
                .collect { payload ->
                    _ensembleSnapshot.value = payload.ensembleSnapshot
                    _brainSnapshot.value = payload.ensembleSnapshot.primarySnapshot
                    _backtestReport.value = payload.labReport
                    _rngDiagnostics.value = payload.rngDiagnostics
                    _prototypeReport.value = payload.prototypeReport
                    _uiState.update { current ->
                        current.copy(
                            prediction = payload.prediction,
                            recordsNewestFirst = payload.recordsNewestFirst
                        )
                    }
                }
        }
    }

    fun selectTab(tab: AppTab) {
        _uiState.update { it.copy(activeTab = tab) }
    }

    fun reportPickerError() {
        val app = getApplication<Application>()
        _uiState.update {
            it.copy(
                statusMessage = app.getString(R.string.error_open_picker),
                isErrorStatus = true
            )
        }
    }

    fun processScreenshots(uris: List<Uri>) {
        if (uris.isEmpty() || _uiState.value.isProcessing) return
        val app = getApplication<Application>()

        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isProcessing = true,
                    processedCount = 0,
                    totalToProcess = uris.size,
                    statusMessage = app.getString(R.string.action_processing),
                    isErrorStatus = false
                )
            }

            try {
                // 优先调用 Gemini 云端多模态视觉识别
                val aiBatch = aiRepository.extractRecordsFromScreenshots(uris) { processed, total ->
                    _uiState.update { current ->
                        current.copy(
                            processedCount = processed,
                            totalToProcess = total,
                            statusMessage = app.getString(
                                R.string.action_processing_progress,
                                processed,
                                total
                            )
                        )
                    }
                }

                var cloudError: String? = aiBatch.lastErrorMessage
                var usedLocalFallback = false

                val extractedRecords = if (aiBatch.records.isNotEmpty()) {
                    aiBatch.records
                } else {
                    Log.w(TAG, "Cloud returned 0 records (err=$cloudError); running local recognizer")
                    usedLocalFallback = true
                    val localReport = localRecognizer.parseBatch(uris) { processed, total ->
                        _uiState.update { current ->
                            current.copy(
                                processedCount = processed,
                                totalToProcess = total,
                                statusMessage = app.getString(
                                    R.string.action_local_processing_progress,
                                    processed,
                                    total
                                )
                            )
                        }
                    }
                    localReport.records
                }

                if (extractedRecords.isEmpty()) {
                    _uiState.update {
                        it.copy(
                            isProcessing = false,
                            activeEngine = ActiveEngine.LOCAL_ADAPTIVE,
                            lastCloudError = cloudError,
                            statusMessage = app.getString(R.string.status_batch_none, uris.size),
                            isErrorStatus = true
                        )
                    }
                    return@launch
                }

                val saveResult = repository.saveBatchDeduplicated(extractedRecords)
                val allSaved = repository.allRecordsChronological.first()
                // 先评估 AI 上一次预测是否命中，再把新数据喂给 5 脑并行集成自主学习
                val ensSnap = autoLearnFromRecords(allSaved, epochs = 10)
                val neuralPred = ensembleManager.predictWithEnsemble(allSaved)
                _ensembleSnapshot.value = ensSnap
                _brainSnapshot.value = ensSnap.primarySnapshot
                val brainResult = BrainTrainingOutcome(ensSnap.primarySnapshot, 10)

                val statusPrefix = if (saveResult.addedCount > 0) {
                    app.getString(
                        R.string.status_batch_added,
                        saveResult.addedCount,
                        saveResult.duplicateCount,
                        saveResult.totalCount
                    )
                } else {
                    app.getString(
                        R.string.status_batch_updated,
                        saveResult.duplicateCount,
                        saveResult.totalCount
                    )
                }

                if (usedLocalFallback) {
                    _uiState.update {
                        it.copy(
                            prediction = neuralPred,
                            activeEngine = ActiveEngine.NEURAL_BRAIN,
                            useNeuralPrediction = true,
                            lastCloudError = cloudError,
                            isProcessing = false,
                            statusMessage = app.getString(
                                R.string.status_brain_auto_learned,
                                statusPrefix,
                                brainResult.snapshot.level
                            ),
                            isErrorStatus = false
                        )
                    }
                } else {
                    runCloudPredictionAndUpdate(allSaved, neuralPred, statusPrefix)
                }
            } catch (e: TimeoutCancellationException) {
                Log.e(TAG, "Batch recognition timed out", e)
                _uiState.update {
                    it.copy(
                        isProcessing = false,
                        activeEngine = ActiveEngine.LOCAL_ADAPTIVE,
                        lastCloudError = "云端请求超时",
                        statusMessage = app.getString(R.string.error_ai_timeout),
                        isErrorStatus = true
                    )
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Batch recognition failed", e)
                _uiState.update {
                    it.copy(
                        isProcessing = false,
                        activeEngine = ActiveEngine.LOCAL_ADAPTIVE,
                        lastCloudError = e.localizedMessage,
                        statusMessage = app.getString(
                            R.string.error_ai_prefix,
                            e.localizedMessage ?: app.getString(R.string.error_read_image)
                        ),
                        isErrorStatus = true
                    )
                }
            }
        }
    }

    fun addManualOutcome(outcome: LadderOutcome, issueNoInput: String, dateTimeInput: String) {
        val app = getApplication<Application>()
        viewModelScope.launch {
            val trimmedIssue = issueNoInput.trim().filter { it.isDigit() }
            val now = System.currentTimeMillis()
            val parsedMillis = parseManualDateTime(dateTimeInput.trim())
                ?: (_uiState.value.prediction.latestRecord?.timestampMillis?.plus(60_000L))
                ?: now
            val formattedTime = formatTime(parsedMillis)
            val recordKey = if (trimmedIssue.isNotEmpty()) {
                "NO_$trimmedIssue"
            } else {
                "MANUAL_$parsedMillis"
            }

            val record = LadderRecord(
                recordKey = recordKey,
                issueNo = trimmedIssue,
                dateTimeText = formattedTime,
                timestampMillis = parsedMillis,
                outcomeCode = outcome.code,
                sourceTag = "手动补录",
                createdAtMillis = now
            )
            val total = repository.saveSingle(record)
            val allSaved = repository.allRecordsChronological.first()
            val ensSnap = autoLearnFromRecords(allSaved, epochs = 8)
            val neuralPred = ensembleManager.predictWithEnsemble(allSaved)
            _ensembleSnapshot.value = ensSnap
            _brainSnapshot.value = ensSnap.primarySnapshot
            val brainResult = BrainTrainingOutcome(ensSnap.primarySnapshot, 8)
            val prefix = app.getString(R.string.status_manual_added, outcome.label, total)
            _uiState.update {
                it.copy(
                    prediction = neuralPred,
                    activeEngine = ActiveEngine.NEURAL_BRAIN,
                    useNeuralPrediction = true,
                    isProcessing = false,
                    statusMessage = app.getString(
                        R.string.status_brain_auto_learned,
                        prefix,
                        brainResult.snapshot.level
                    ),
                    isErrorStatus = false
                )
            }
        }
    }

    fun retryCloudPrediction() {
        if (_uiState.value.isProcessing) return
        val app = getApplication<Application>()
        viewModelScope.launch {
            val allSaved = repository.allRecordsChronological.first()
            if (allSaved.isEmpty()) return@launch
            val baseline = PredictionEngine.predict(allSaved)
            val prefix = app.getString(R.string.header_memory_count, allSaved.size)
            _uiState.update {
                it.copy(
                    isProcessing = true,
                    statusMessage = app.getString(R.string.action_processing),
                    isErrorStatus = false
                )
            }
            runCloudPredictionAndUpdate(allSaved, baseline, prefix)
        }
    }

    fun deleteRecord(recordKey: String) {
        val app = getApplication<Application>()
        viewModelScope.launch {
            repository.deleteRecord(recordKey)
            _uiState.update {
                it.copy(
                    activeEngine = ActiveEngine.LOCAL_ADAPTIVE,
                    statusMessage = app.getString(R.string.status_record_deleted),
                    isErrorStatus = false
                )
            }
        }
    }

    private suspend fun runCloudPredictionAndUpdate(
        allSaved: List<LadderRecord>,
        baseline: PredictionResult,
        statusPrefix: String
    ) {
        val app = getApplication<Application>()
        try {
            val aiPrediction = aiRepository.predictFromFullMemory(allSaved, baseline)
            _uiState.update {
                it.copy(
                    prediction = aiPrediction,
                    activeEngine = ActiveEngine.CLOUD_GEMINI,
                    lastCloudError = null,
                    isProcessing = false,
                    statusMessage = app.getString(R.string.status_ai_calibrated, statusPrefix),
                    isErrorStatus = false
                )
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "Cloud AI prediction unavailable; using built-in neural brain", e)
            _uiState.update {
                it.copy(
                    prediction = baseline,
                    activeEngine = ActiveEngine.NEURAL_BRAIN,
                    useNeuralPrediction = true,
                    lastCloudError = e.localizedMessage ?: "云端 AI 暂不可用（可能为 App Check 或网络限制）",
                    isProcessing = false,
                    statusMessage = app.getString(R.string.status_local_calibrated, statusPrefix),
                    isErrorStatus = false
                )
            }
        }
    }

    fun clearAllRecords() {
        val app = getApplication<Application>()
        viewModelScope.launch {
            repository.clearAll()
            _uiState.update {
                it.copy(
                    activeEngine = ActiveEngine.LOCAL_ADAPTIVE,
                    lastCloudError = null,
                    statusMessage = app.getString(R.string.status_memory_cleared),
                    isErrorStatus = false
                )
            }
        }
    }

    private fun parseManualDateTime(input: String): Long? {
        if (input.isBlank()) return null
        return runCatching {
            val sdf = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)
            sdf.isLenient = false
            sdf.parse(input)?.time
        }.getOrNull()
    }

    private fun formatTime(millis: Long): String {
        val sdf = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)
        return sdf.format(Date(millis))
    }

    fun togglePredictionEngine(useNeural: Boolean) {
        viewModelScope.launch {
            val allSaved = repository.allRecordsChronological.first()
            val pred = kotlinx.coroutines.withContext(Dispatchers.Default) {
                if (useNeural && allSaved.isNotEmpty()) {
                    ensembleManager.predictWithEnsemble(allSaved)
                } else {
                    PredictionEngine.predict(allSaved)
                }
            }
            val snap = ensembleManager.getSnapshot()
            _ensembleSnapshot.value = snap
            _brainSnapshot.value = snap.primarySnapshot
            _uiState.update {
                it.copy(
                    useNeuralPrediction = useNeural,
                    activeEngine = if (useNeural) ActiveEngine.NEURAL_BRAIN else ActiveEngine.LOCAL_ADAPTIVE,
                    prediction = pred
                )
            }
        }
    }

    fun trainNeuralBrain(epochs: Int = 30) {
        if (_uiState.value.isBrainTraining) return
        val app = getApplication<Application>()
        viewModelScope.launch {
            val allSaved = repository.allRecordsChronological.first()
            if (allSaved.size < 2) {
                _uiState.update {
                    it.copy(
                        statusMessage = app.getString(R.string.brain_need_more_data),
                        isErrorStatus = true
                    )
                }
                return@launch
            }
            val targetTotalSteps = epochs * ensembleManager.memberCount
            _uiState.update {
                it.copy(
                    isBrainTraining = true,
                    brainTrainEpochCurrent = 0,
                    brainTrainEpochTotal = targetTotalSteps,
                    brainTrainLiveLoss = null
                )
            }
            val ensSnap = kotlinx.coroutines.withContext(Dispatchers.Default) {
                ensembleManager.trainAllParallel(
                    recordsChronological = allSaved,
                    epochs = epochs
                ) { current, total, loss ->
                    _uiState.update { state ->
                        state.copy(
                            brainTrainEpochCurrent = current,
                            brainTrainEpochTotal = total,
                            brainTrainLiveLoss = loss
                        )
                    }
                }
            }
            val newPred = kotlinx.coroutines.withContext(Dispatchers.Default) {
                ensembleManager.predictWithEnsemble(allSaved)
            }
            _ensembleSnapshot.value = ensSnap
            _brainSnapshot.value = ensSnap.primarySnapshot
            _uiState.update {
                it.copy(
                    prediction = newPred,
                    activeEngine = ActiveEngine.NEURAL_BRAIN,
                    useNeuralPrediction = true,
                    isBrainTraining = false,
                    brainTrainEpochCurrent = targetTotalSteps,
                    brainTrainEpochTotal = targetTotalSteps,
                    brainTrainLiveLoss = ensSnap.ensembleValLogLoss ?: ensSnap.primarySnapshot.lastLoss,
                    statusMessage = app.getString(
                        R.string.status_brain_trained_done,
                        epochs,
                        ensSnap.primarySnapshot.level,
                        ensSnap.primarySnapshot.levelTitle
                    ),
                    isErrorStatus = false
                )
            }
        }
    }

    fun resetNeuralBrain() {
        val app = getApplication<Application>()
        viewModelScope.launch {
            ensembleManager.resetAll()
            val allSaved = repository.allRecordsChronological.first()
            val pred = kotlinx.coroutines.withContext(Dispatchers.Default) {
                PredictionEngine.predict(allSaved)
            }
            val snap = ensembleManager.getSnapshot()
            _ensembleSnapshot.value = snap
            _brainSnapshot.value = snap.primarySnapshot
            _uiState.update {
                it.copy(
                    prediction = pred,
                    statusMessage = app.getString(R.string.status_brain_reset),
                    isErrorStatus = false
                )
            }
        }
    }

    private suspend fun autoLearnFromRecords(
        allSaved: List<LadderRecord>,
        epochs: Int
    ): EnsembleSnapshot = kotlinx.coroutines.withContext(Dispatchers.Default) {
        val latest = allSaved.maxWithOrNull(
            compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo }
        )
        ensembleManager.evaluateIncomingLatest(latest)
        if (allSaved.size >= 2) {
            ensembleManager.trainAllParallel(allSaved, epochs = epochs)
        } else {
            ensembleManager.getSnapshot()
        }
    }

    fun startLiveCapture(resultCode: Int, data: Intent) {
        ScreenCaptureService.start(getApplication(), resultCode, data)
    }

    fun stopLiveCapture() {
        ScreenCaptureService.stop(getApplication())
    }

    fun downloadQwenModel(source: ModelSource) {
        onDeviceLlm.downloadQwenModel(source)
    }

    fun importLocalModel(uri: Uri) {
        onDeviceLlm.importLocalModel(uri)
    }

    fun setPreferredLlmBackend(mode: LlmBackendMode) {
        onDeviceLlm.setPreferredBackend(mode)
    }

    fun reloadLocalModel() {
        onDeviceLlm.reloadExistingModel()
    }

    fun deleteLocalModel() {
        onDeviceLlm.deleteModel()
    }

    fun cancelLlmTransferOrGeneration() {
        onDeviceLlm.cancelTransferOrGeneration()
    }

    fun analyzeWithLocalLlm() {
        val current = _uiState.value
        onDeviceLlm.analyzePrediction(current.prediction, current.recordsNewestFirst)
    }

    fun askLocalLlm(question: String) {
        val current = _uiState.value
        onDeviceLlm.askCustomQuestion(question, current.prediction, current.recordsNewestFirst)
    }

    override fun onCleared() {
        super.onCleared()
        localRecognizer.close()
        onDeviceLlm.close()
    }

    companion object {
        private const val TAG = "MainViewModel"
    }
}
