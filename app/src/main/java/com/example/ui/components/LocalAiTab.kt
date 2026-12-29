package com.example.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Send
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.CloudDownload
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.StopCircle
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.R
import com.example.ai.EnsembleSnapshot
import com.example.ai.LlmBackendMode
import com.example.ai.ModelSource
import com.example.ai.NeuralBrainSnapshot
import com.example.ai.OnDeviceLlmManager
import com.example.ai.OnDeviceLlmState
import com.example.ai.OnDeviceModelPhase
import com.example.capture.LiveCaptureState
import com.example.domain.BacktestLabReport
import com.example.domain.LadderPrototypeReport
import com.example.domain.RngDiagnosticsReport
import com.example.ui.theme.BallBlue
import com.example.ui.theme.BallBlueBorder
import com.example.ui.theme.BallBlueSoft
import com.example.ui.theme.BallRed
import com.example.ui.theme.BallRedBorder
import com.example.ui.theme.BallRedSoft
import com.example.ui.theme.HairlineBorder
import com.example.ui.theme.InkPrimary
import com.example.ui.theme.InkSecondary
import com.example.ui.theme.InkTertiary
import com.example.ui.theme.PureWhite
import com.example.ui.theme.SoftSurface
import com.example.ui.theme.TrackBackground

@Composable
fun LocalAiTab(
    brainSnapshot: NeuralBrainSnapshot,
    ensembleSnapshot: EnsembleSnapshot?,
    isBrainTraining: Boolean,
    brainTrainEpochCurrent: Int,
    brainTrainEpochTotal: Int,
    brainTrainLiveLoss: Float?,
    onTrainBrain: (Int) -> Unit,
    onResetBrain: () -> Unit,
    backtestReport: BacktestLabReport?,
    rngDiagnostics: RngDiagnosticsReport?,
    prototypeReport: LadderPrototypeReport? = null,
    liveCaptureState: LiveCaptureState,
    hasOverlayPermission: Boolean,
    onRequestOverlayPermission: () -> Unit,
    onReshowOverlay: () -> Unit,
    onStartLiveCapture: () -> Unit,
    onStopLiveCapture: () -> Unit,
    llmState: OnDeviceLlmState,
    totalRecords: Int,
    onDownloadModel: (ModelSource) -> Unit,
    onImportLocalModel: () -> Unit,
    onSelectBackend: (LlmBackendMode) -> Unit,
    onReloadModel: () -> Unit,
    onDeleteModel: () -> Unit,
    onCancel: () -> Unit,
    onAnalyzeCurrentData: () -> Unit,
    onAskQuestion: (String) -> Unit,
    modifier: Modifier = Modifier
) {
    var questionText by remember { mutableStateOf("") }

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Spacer(modifier = Modifier.height(4.dp))

        // 1. 内置免下载、可自主训练成长的专属 GRU 神经 AI 大脑
        NeuralBrainCard(
            snapshot = brainSnapshot,
            ensembleSnapshot = ensembleSnapshot,
            totalRecords = totalRecords,
            isTraining = isBrainTraining,
            trainEpochCurrent = brainTrainEpochCurrent,
            trainEpochTotal = brainTrainEpochTotal,
            liveLoss = brainTrainLiveLoss,
            onTrainClick = onTrainBrain,
            onResetClick = onResetBrain
        )

        // 2. 梯子原型底层双源解构（起点轨道 × 横线梯数 → 异或单/双）
        LadderPrototypeCard(report = prototypeReport)

        // 3. 本地 8 模型样本外回测与校准实验室
        BacktestLabCard(report = backtestReport)

        // 4. 真·随机性统计体检（卡方 / 游程 / 自相关 / 条件熵）
        RngDiagnosticsCard(report = rngDiagnostics)

        // 4. 官方单应用实时屏幕读取（MediaProjection）自动喂养 AI
        LiveCaptureCard(
            captureState = liveCaptureState,
            hasOverlayPermission = hasOverlayPermission,
            onRequestOverlayPermission = onRequestOverlayPermission,
            onReshowOverlay = onReshowOverlay,
            onStartClick = onStartLiveCapture,
            onStopClick = onStopLiveCapture
        )

        Spacer(modifier = Modifier.height(4.dp))

        Text(
            text = stringResource(R.string.local_ai_section_optional),
            fontSize = 12.sp,
            fontWeight = FontWeight.SemiBold,
            color = InkSecondary,
            modifier = Modifier.padding(horizontal = 4.dp)
        )

        // 2. 可选：Qwen3-0.6B 手机端离线对话大模型
        ModelStatusCard(
            llmState = llmState,
            onSelectBackend = onSelectBackend,
            onReloadModel = onReloadModel,
            onDeleteModel = onDeleteModel,
            onCancel = onCancel
        )

        if (!llmState.errorMessage.isNullOrBlank()) {
            Surface(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(14.dp),
                color = BallRedSoft,
                border = BorderStroke(1.dp, BallRedBorder)
            ) {
                Text(
                    text = llmState.errorMessage,
                    style = MaterialTheme.typography.bodySmall,
                    color = BallRed,
                    modifier = Modifier.padding(12.dp)
                )
            }
        }

        if (!llmState.hasLocalFile &&
            llmState.phase != OnDeviceModelPhase.DOWNLOADING &&
            llmState.phase != OnDeviceModelPhase.IMPORTING
        ) {
            ModelSetupCard(
                onDownloadMirror = { onDownloadModel(ModelSource.HF_MIRROR) },
                onDownloadOfficial = { onDownloadModel(ModelSource.HUGGING_FACE) },
                onImportLocalModel = onImportLocalModel
            )
        } else if (llmState.phase == OnDeviceModelPhase.READY ||
            llmState.phase == OnDeviceModelPhase.GENERATING
        ) {
            LocalAiConversationCard(
                llmState = llmState,
                totalRecords = totalRecords,
                questionText = questionText,
                onQuestionChange = { questionText = it },
                onAnalyzeClick = onAnalyzeCurrentData,
                onAskClick = {
                    val q = questionText.trim()
                    if (q.isNotEmpty()) {
                        onAskQuestion(q)
                        questionText = ""
                    }
                },
                onStopClick = onCancel
            )
            // 允许用户随时切换其他 .litertlm 本地模型文件
            OutlinedButton(
                onClick = onImportLocalModel,
                enabled = !llmState.isBusy,
                shape = RoundedCornerShape(14.dp),
                border = BorderStroke(1.dp, HairlineBorder),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(48.dp)
                    .testTag("replace_local_model_button")
            ) {
                Icon(
                    imageVector = Icons.Rounded.FolderOpen,
                    contentDescription = null,
                    tint = InkSecondary,
                    modifier = Modifier.size(18.dp)
                )
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    text = stringResource(R.string.local_ai_replace_model),
                    color = InkSecondary,
                    fontSize = 13.sp
                )
            }
        }

        Text(
            text = stringResource(R.string.local_ai_footnote),
            style = MaterialTheme.typography.labelSmall,
            color = InkTertiary,
            textAlign = TextAlign.Center,
            modifier = Modifier
                .fillMaxWidth()
                .padding(bottom = 12.dp)
        )
    }
}

@Composable
private fun ModelStatusCard(
    llmState: OnDeviceLlmState,
    onSelectBackend: (LlmBackendMode) -> Unit,
    onReloadModel: () -> Unit,
    onDeleteModel: () -> Unit,
    onCancel: () -> Unit
) {
    val badgeText = when (llmState.phase) {
        OnDeviceModelPhase.NOT_INSTALLED -> stringResource(R.string.local_ai_status_not_installed)
        OnDeviceModelPhase.DOWNLOADING -> stringResource(R.string.local_ai_status_downloading)
        OnDeviceModelPhase.IMPORTING -> stringResource(R.string.local_ai_status_importing)
        OnDeviceModelPhase.LOADING -> stringResource(R.string.local_ai_status_loading)
        OnDeviceModelPhase.READY -> stringResource(R.string.local_ai_status_ready)
        OnDeviceModelPhase.GENERATING -> stringResource(R.string.local_ai_status_generating)
        OnDeviceModelPhase.ERROR -> stringResource(R.string.local_ai_status_error)
    }
    val isActive = llmState.phase == OnDeviceModelPhase.READY || llmState.phase == OnDeviceModelPhase.GENERATING
    val isErr = llmState.phase == OnDeviceModelPhase.ERROR

    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .testTag("local_ai_status_card"),
        shape = RoundedCornerShape(22.dp),
        color = PureWhite,
        border = BorderStroke(if (isActive) 1.5.dp else 1.dp, if (isActive) BallBlueBorder else HairlineBorder)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Box(
                        modifier = Modifier
                            .size(34.dp)
                            .clip(CircleShape)
                            .background(if (isActive) BallBlueSoft else SoftSurface),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Memory,
                            contentDescription = null,
                            tint = if (isActive) BallBlue else InkPrimary,
                            modifier = Modifier.size(19.dp)
                        )
                    }
                    Column {
                        Text(
                            text = stringResource(R.string.local_ai_title),
                            fontSize = 16.sp,
                            fontWeight = FontWeight.Bold,
                            color = InkPrimary
                        )
                        Text(
                            text = llmState.modelFileName ?: stringResource(R.string.local_ai_subtitle_default),
                            fontSize = 11.sp,
                            color = InkSecondary
                        )
                    }
                }

                Surface(
                    shape = RoundedCornerShape(999.dp),
                    color = when {
                        isActive -> BallBlueSoft
                        isErr -> BallRedSoft
                        else -> SoftSurface
                    }
                ) {
                    Text(
                        text = badgeText,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = when {
                            isActive -> BallBlue
                            isErr -> BallRed
                            else -> InkSecondary
                        },
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                    )
                }
            }

            if (llmState.phase == OnDeviceModelPhase.DOWNLOADING || llmState.phase == OnDeviceModelPhase.IMPORTING) {
                val pct = (llmState.downloadFraction * 100f).toInt()
                LinearProgressIndicator(
                    progress = { llmState.downloadFraction },
                    color = BallBlue,
                    trackColor = TrackBackground,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(6.dp)
                        .clip(CircleShape)
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "${OnDeviceLlmManager.formatMb(llmState.downloadProgressBytes)} / ${
                            OnDeviceLlmManager.formatMb(llmState.downloadTotalBytes)
                        }（$pct%）",
                        fontSize = 12.sp,
                        color = InkSecondary
                    )
                    TextButton(
                        onClick = onCancel,
                        modifier = Modifier.testTag("cancel_model_transfer_button")
                    ) {
                        Text(
                            text = stringResource(R.string.action_cancel),
                            color = BallRed,
                            fontSize = 12.sp
                        )
                    }
                }
            } else if (llmState.phase == OnDeviceModelPhase.LOADING) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(18.dp),
                        strokeWidth = 2.dp,
                        color = BallBlue
                    )
                    Text(
                        text = stringResource(R.string.local_ai_loading_hint),
                        fontSize = 12.sp,
                        color = InkSecondary
                    )
                }
            }

            if (llmState.hasLocalFile) {
                val infoParts = buildList {
                    add(OnDeviceLlmManager.formatMb(llmState.modelSizeBytes))
                    llmState.activeBackendLabel?.let { add("后端：$it") }
                }
                Text(
                    text = infoParts.joinToString(" · "),
                    fontSize = 12.sp,
                    color = InkSecondary
                )

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    LlmBackendMode.entries.forEach { mode ->
                        FilterChip(
                            selected = llmState.preferredBackend == mode,
                            onClick = { onSelectBackend(mode) },
                            enabled = !llmState.isBusy,
                            label = { Text(text = mode.label, fontSize = 12.sp) },
                            colors = FilterChipDefaults.filterChipColors(
                                selectedContainerColor = BallBlueSoft,
                                selectedLabelColor = BallBlue
                            ),
                            modifier = Modifier.testTag("backend_chip_${mode.name.lowercase()}")
                        )
                    }
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.End,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    if (llmState.phase == OnDeviceModelPhase.ERROR || llmState.phase == OnDeviceModelPhase.NOT_INSTALLED) {
                        TextButton(
                            onClick = onReloadModel,
                            modifier = Modifier.testTag("reload_model_button")
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Refresh,
                                contentDescription = null,
                                tint = BallBlue,
                                modifier = Modifier.size(16.dp)
                            )
                            Spacer(modifier = Modifier.width(4.dp))
                            Text(
                                text = stringResource(R.string.local_ai_reload),
                                color = BallBlue,
                                fontSize = 12.sp
                            )
                        }
                    }
                    IconButton(
                        onClick = onDeleteModel,
                        modifier = Modifier.testTag("delete_local_model_button")
                    ) {
                        Icon(
                            imageVector = Icons.Outlined.DeleteOutline,
                            contentDescription = stringResource(R.string.cd_delete_model_button),
                            tint = InkSecondary,
                            modifier = Modifier.size(20.dp)
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun ModelSetupCard(
    onDownloadMirror: () -> Unit,
    onDownloadOfficial: () -> Unit,
    onImportLocalModel: () -> Unit
) {
    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .testTag("local_ai_setup_card"),
        shape = RoundedCornerShape(22.dp),
        color = PureWhite,
        border = BorderStroke(1.dp, HairlineBorder)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Text(
                text = stringResource(R.string.local_ai_setup_title),
                fontSize = 15.sp,
                fontWeight = FontWeight.Bold,
                color = InkPrimary
            )
            Text(
                text = stringResource(R.string.local_ai_setup_desc),
                style = MaterialTheme.typography.bodySmall,
                color = InkSecondary
            )

            Button(
                onClick = onDownloadMirror,
                shape = RoundedCornerShape(14.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = InkPrimary,
                    contentColor = PureWhite
                ),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(50.dp)
                    .testTag("download_mirror_model_button")
            ) {
                Icon(
                    imageVector = Icons.Rounded.CloudDownload,
                    contentDescription = null,
                    modifier = Modifier.size(19.dp)
                )
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    text = stringResource(R.string.local_ai_download_mirror),
                    fontSize = 14.sp,
                    fontWeight = FontWeight.SemiBold
                )
            }

            OutlinedButton(
                onClick = onDownloadOfficial,
                shape = RoundedCornerShape(14.dp),
                border = BorderStroke(1.dp, HairlineBorder),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(48.dp)
                    .testTag("download_official_model_button")
            ) {
                Text(
                    text = stringResource(R.string.local_ai_download_official),
                    fontSize = 13.sp,
                    color = InkPrimary
                )
            }

            OutlinedButton(
                onClick = onImportLocalModel,
                shape = RoundedCornerShape(14.dp),
                border = BorderStroke(1.dp, BallBlueBorder),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(48.dp)
                    .testTag("import_local_model_button")
            ) {
                Icon(
                    imageVector = Icons.Rounded.FolderOpen,
                    contentDescription = null,
                    tint = BallBlue,
                    modifier = Modifier.size(18.dp)
                )
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    text = stringResource(R.string.local_ai_import_file),
                    fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = BallBlue
                )
            }
        }
    }
}

@Composable
private fun LocalAiConversationCard(
    llmState: OnDeviceLlmState,
    totalRecords: Int,
    questionText: String,
    onQuestionChange: (String) -> Unit,
    onAnalyzeClick: () -> Unit,
    onAskClick: () -> Unit,
    onStopClick: () -> Unit
) {
    val isGenerating = llmState.phase == OnDeviceModelPhase.GENERATING

    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .testTag("local_ai_chat_card"),
        shape = RoundedCornerShape(22.dp),
        color = PureWhite,
        border = BorderStroke(1.dp, HairlineBorder)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Button(
                onClick = if (isGenerating) onStopClick else onAnalyzeClick,
                enabled = isGenerating || totalRecords > 0,
                shape = RoundedCornerShape(14.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = if (isGenerating) BallRed else InkPrimary,
                    contentColor = PureWhite
                ),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(50.dp)
                    .testTag("local_ai_analyze_button")
            ) {
                Icon(
                    imageVector = if (isGenerating) Icons.Rounded.StopCircle else Icons.Rounded.AutoAwesome,
                    contentDescription = null,
                    modifier = Modifier.size(19.dp)
                )
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    text = if (isGenerating) {
                        stringResource(R.string.local_ai_stop_generation)
                    } else if (totalRecords > 0) {
                        stringResource(R.string.local_ai_analyze_now, totalRecords)
                    } else {
                        stringResource(R.string.local_ai_need_records)
                    },
                    fontSize = 14.sp,
                    fontWeight = FontWeight.SemiBold
                )
            }

            if (!llmState.lastQuestion.isNullOrBlank() || llmState.responseText.isNotBlank()) {
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(16.dp),
                    color = SoftSurface,
                    border = BorderStroke(1.dp, HairlineBorder)
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        llmState.lastQuestion?.let { q ->
                            Text(
                                text = "问：$q",
                                fontSize = 12.sp,
                                fontWeight = FontWeight.SemiBold,
                                color = InkSecondary
                            )
                        }
                        if (llmState.responseText.isBlank() && isGenerating) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(14.dp),
                                    strokeWidth = 2.dp,
                                    color = BallBlue
                                )
                                Text(
                                    text = stringResource(R.string.local_ai_thinking),
                                    fontSize = 13.sp,
                                    color = InkSecondary
                                )
                            }
                        } else {
                            Text(
                                text = llmState.responseText,
                                fontSize = 14.sp,
                                lineHeight = 22.sp,
                                color = InkPrimary
                            )
                        }
                    }
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                OutlinedTextField(
                    value = questionText,
                    onValueChange = onQuestionChange,
                    placeholder = {
                        Text(
                            text = stringResource(R.string.local_ai_input_hint),
                            fontSize = 13.sp
                        )
                    },
                    singleLine = true,
                    shape = RoundedCornerShape(14.dp),
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = BallBlue,
                        unfocusedBorderColor = HairlineBorder,
                        focusedContainerColor = PureWhite,
                        unfocusedContainerColor = PureWhite
                    ),
                    modifier = Modifier
                        .weight(1f)
                        .testTag("local_ai_question_input")
                )
                Surface(
                    onClick = { if (isGenerating) onStopClick() else onAskClick() },
                    enabled = isGenerating || questionText.isNotBlank(),
                    shape = RoundedCornerShape(14.dp),
                    color = if (isGenerating) BallRedSoft else BallBlueSoft,
                    modifier = Modifier
                        .size(48.dp)
                        .testTag("local_ai_send_button")
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Icon(
                            imageVector = if (isGenerating) Icons.Rounded.StopCircle else Icons.AutoMirrored.Rounded.Send,
                            contentDescription = stringResource(R.string.cd_send_question_button),
                            tint = if (isGenerating) BallRed else BallBlue,
                            modifier = Modifier.size(20.dp)
                        )
                    }
                }
            }
        }
    }
}
