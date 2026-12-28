package com.example.ui

import android.app.Application
import android.net.Uri
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.R
import com.example.data.LadderDatabase
import com.example.data.LadderOutcome
import com.example.data.LadderRecord
import com.example.data.LadderRepository
import com.example.domain.AiRepository
import com.example.domain.CloudAiStatus
import com.example.domain.FirebaseAiRepository
import com.example.domain.PredictionEngine
import com.example.domain.PredictionResult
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

data class MainUiState(
    val prediction: PredictionResult = PredictionEngine.predict(emptyList()),
    val isProcessing: Boolean = false,
    val processedCount: Int = 0,
    val totalToProcess: Int = 0,
    val statusMessage: String? = null,
    val isErrorStatus: Boolean = false,
    val cloudAiStatus: CloudAiStatus = CloudAiStatus.Ready
)

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val database = LadderDatabase.getInstance(application)
    private val repository = LadderRepository(database.ladderRecordDao())
    private val aiRepository: AiRepository = FirebaseAiRepository(application)
    private val localRecognizer = LocalScreenshotRecognizer(application)

    private val _uiState = MutableStateFlow(
        MainUiState(cloudAiStatus = aiRepository.getCloudAiStatus())
    )
    val uiState: StateFlow<MainUiState> = _uiState.asStateFlow()

    init {
        viewModelScope.launch {
            repository.allRecordsChronological
                .map { records -> PredictionEngine.predict(records) }
                .flowOn(Dispatchers.Default)
                .collect { predictionResult ->
                    _uiState.update { current ->
                        current.copy(prediction = predictionResult)
                    }
                }
        }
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

                // 若云端失败或未返回记录，自动用本地 ML Kit + 几何色彩识别器复核（避免因侧载授权/网络/局部裁剪漏检）
                var usedLocalFallback = false
                val extractedRecords = if (aiBatch.records.isNotEmpty()) {
                    aiBatch.records
                } else {
                    Log.w(
                        TAG,
                        "Cloud AI returned 0 records (err=${aiBatch.lastErrorMessage}); running local recognizer"
                    )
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
                    val errorMsg = aiBatch.lastErrorMessage
                    val message = if (usedLocalFallback && !errorMsg.isNullOrBlank()) {
                        app.getString(R.string.status_batch_none)
                    } else if (!errorMsg.isNullOrBlank()) {
                        app.getString(R.string.error_ai_prefix, errorMsg)
                    } else {
                        app.getString(R.string.status_batch_none)
                    }
                    _uiState.update {
                        it.copy(
                            isProcessing = false,
                            statusMessage = message,
                            isErrorStatus = true
                        )
                    }
                    return@launch
                }

                val saveResult = repository.saveBatchDeduplicated(extractedRecords)
                val allSaved = repository.allRecordsChronological.first()
                val baseline = PredictionEngine.predict(allSaved)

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
                            prediction = baseline,
                            isProcessing = false,
                            statusMessage = app.getString(
                                R.string.status_local_fallback_notice,
                                statusPrefix
                            ),
                            isErrorStatus = false
                        )
                    }
                } else {
                    runCloudPredictionAndUpdate(allSaved, baseline, statusPrefix)
                }
            } catch (e: TimeoutCancellationException) {
                Log.e(TAG, "Batch AI recognition timed out", e)
                _uiState.update {
                    it.copy(
                        isProcessing = false,
                        statusMessage = app.getString(R.string.error_ai_timeout),
                        isErrorStatus = true
                    )
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Batch AI recognition failed", e)
                _uiState.update {
                    it.copy(
                        isProcessing = false,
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

    fun addManualOutcome(outcome: LadderOutcome) {
        val app = getApplication<Application>()
        viewModelScope.launch {
            val now = System.currentTimeMillis()
            val formattedTime = formatNow(now)
            val record = LadderRecord(
                recordKey = "MANUAL_$now",
                issueNo = "",
                dateTimeText = formattedTime,
                timestampMillis = now,
                outcomeCode = outcome.code,
                sourceTag = "手动补录",
                createdAtMillis = now
            )
            val total = repository.saveSingle(record)
            val allSaved = repository.allRecordsChronological.first()
            val baseline = PredictionEngine.predict(allSaved)
            val prefix = app.getString(R.string.status_manual_added, outcome.label, total)
            _uiState.update {
                it.copy(isProcessing = true, statusMessage = prefix, isErrorStatus = false)
            }
            runCloudPredictionAndUpdate(allSaved, baseline, prefix)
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
                    isProcessing = false,
                    statusMessage = app.getString(R.string.status_ai_calibrated, statusPrefix),
                    isErrorStatus = false
                )
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "AI prediction failed; keeping transparent local model result", e)
            _uiState.update {
                it.copy(
                    prediction = baseline,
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
                    statusMessage = app.getString(R.string.status_memory_cleared),
                    isErrorStatus = false
                )
            }
        }
    }

    private fun formatNow(millis: Long): String {
        val sdf = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)
        return sdf.format(Date(millis))
    }

    override fun onCleared() {
        super.onCleared()
        localRecognizer.close()
    }

    companion object {
        private const val TAG = "MainViewModel"
    }
}
