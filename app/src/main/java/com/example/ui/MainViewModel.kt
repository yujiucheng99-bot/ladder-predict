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

                if (aiBatch.records.isEmpty()) {
                    val errorMsg = aiBatch.lastErrorMessage
                    val message = if (!errorMsg.isNullOrBlank()) {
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

                val saveResult = repository.saveBatchDeduplicated(aiBatch.records)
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

                runCloudPredictionAndUpdate(allSaved, baseline, statusPrefix)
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
            _uiState.update { it.copy(isProcessing = true, statusMessage = prefix, isErrorStatus = false) }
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
        } catch (e: TimeoutCancellationException) {
            Log.e(TAG, "AI prediction timed out", e)
            _uiState.update {
                it.copy(
                    prediction = baseline,
                    isProcessing = false,
                    statusMessage = app.getString(R.string.error_ai_timeout),
                    isErrorStatus = true
                )
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "AI prediction failed", e)
            _uiState.update {
                it.copy(
                    prediction = baseline,
                    isProcessing = false,
                    statusMessage = app.getString(
                        R.string.error_ai_prefix,
                        e.localizedMessage ?: "AI 预测校准失败"
                    ),
                    isErrorStatus = true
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

    companion object {
        private const val TAG = "MainViewModel"
    }
}
