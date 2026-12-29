package com.example.ui

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.AutoAwesome
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material.icons.outlined.History
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.Psychology
import androidx.compose.material.icons.rounded.AddCircleOutline
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.History
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.Psychology
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.R
import com.example.capture.ScreenCaptureService
import com.example.data.LadderOutcome
import com.example.data.LadderRecord
import com.example.domain.OutcomeProbability
import com.example.domain.PredictionResult
import com.example.ui.components.HistoryTab
import com.example.ui.components.LadderBallBadge
import com.example.ui.components.LocalAiTab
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
fun MainScreen(viewModel: MainViewModel) {
    val context = LocalContext.current
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()
    val llmState by viewModel.llmState.collectAsStateWithLifecycle()
    val brainSnapshot by viewModel.brainSnapshot.collectAsStateWithLifecycle()
    val ensembleSnapshot by viewModel.ensembleSnapshot.collectAsStateWithLifecycle()
    val backtestReport by viewModel.backtestReport.collectAsStateWithLifecycle()
    val rngDiagnostics by viewModel.rngDiagnostics.collectAsStateWithLifecycle()
    val prototypeReport by viewModel.prototypeReport.collectAsStateWithLifecycle()
    val liveCaptureState by viewModel.liveCaptureState.collectAsStateWithLifecycle()
    var showClearDialog by remember { mutableStateOf(false) }
    var showManualDialog by remember { mutableStateOf(false) }
    var showAiInfoDialog by remember { mutableStateOf(false) }
    var hasOverlayPermission by remember {
        mutableStateOf(
            Build.VERSION.SDK_INT < Build.VERSION_CODES.M || Settings.canDrawOverlays(context)
        )
    }

    LifecycleEventEffect(Lifecycle.Event.ON_RESUME) {
        val granted = Build.VERSION.SDK_INT < Build.VERSION_CODES.M || Settings.canDrawOverlays(context)
        if (granted && !hasOverlayPermission && liveCaptureState.isCapturing) {
            ScreenCaptureService.refreshOverlay(context)
        }
        hasOverlayPermission = granted
    }

    fun requestOverlayPermission() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            val intent = Intent(
                Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                Uri.parse("package:${context.packageName}")
            )
            runCatching { context.startActivity(intent) }
                .onFailure {
                    runCatching { context.startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION)) }
                }
        }
    }

    // 从二级页面按系统返回键回到「预测」首页
    BackHandler(enabled = uiState.activeTab != AppTab.PREDICT) {
        viewModel.selectTab(AppTab.PREDICT)
    }

    val mediaProjectionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.StartActivityForResult()
    ) { result ->
        val data = result.data
        if (result.resultCode == Activity.RESULT_OK && data != null) {
            viewModel.startLiveCapture(result.resultCode, data)
        }
    }

    fun launchSingleAppCaptureDialog() {
        runCatching {
            val mgr = context.getSystemService(MediaProjectionManager::class.java)
            mediaProjectionLauncher.launch(mgr.createScreenCaptureIntent())
        }.onFailure {
            viewModel.reportPickerError()
        }
    }

    val notificationPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) {
        // 无论通知权限是否允许，都继续拉起官方单应用屏幕共享选择弹窗
        launchSingleAppCaptureDialog()
    }

    fun requestLiveCapture() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            notificationPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
        } else {
            launchSingleAppCaptureDialog()
        }
    }

    val photoPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickMultipleVisualMedia(maxItems = 50)
    ) { uris ->
        if (uris.isNotEmpty()) {
            viewModel.selectTab(AppTab.PREDICT)
            viewModel.processScreenshots(uris)
        }
    }

    val fallbackPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenMultipleDocuments()
    ) { uris ->
        if (uris.isNotEmpty()) {
            viewModel.selectTab(AppTab.PREDICT)
            viewModel.processScreenshots(uris)
        }
    }

    val modelFilePickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            viewModel.importLocalModel(uri)
        }
    }

    fun launchPrimaryPicker() {
        runCatching {
            photoPickerLauncher.launch(
                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageAndVideo)
            )
        }.onFailure {
            runCatching { fallbackPickerLauncher.launch(arrayOf("image/*", "video/*")) }
                .onFailure { viewModel.reportPickerError() }
        }
    }

    fun launchFallbackPicker() {
        runCatching { fallbackPickerLauncher.launch(arrayOf("image/*", "video/*")) }
            .onFailure { viewModel.reportPickerError() }
    }

    Scaffold(
        containerColor = PureWhite,
        contentWindowInsets = WindowInsets.safeDrawing,
        bottomBar = {
            Column(modifier = Modifier.background(PureWhite)) {
                HorizontalDivider(thickness = 1.dp, color = HairlineBorder)
                NavigationBar(
                    containerColor = PureWhite,
                    tonalElevation = 0.dp
                ) {
                    NavigationBarItem(
                        selected = uiState.activeTab == AppTab.PREDICT,
                        onClick = { viewModel.selectTab(AppTab.PREDICT) },
                        icon = {
                            Icon(
                                imageVector = if (uiState.activeTab == AppTab.PREDICT) {
                                    Icons.Rounded.AutoAwesome
                                } else {
                                    Icons.Outlined.AutoAwesome
                                },
                                contentDescription = stringResource(R.string.tab_predict)
                            )
                        },
                        label = { Text(text = stringResource(R.string.tab_predict)) },
                        colors = NavigationBarItemDefaults.colors(
                            selectedIconColor = InkPrimary,
                            selectedTextColor = InkPrimary,
                            indicatorColor = SoftSurface,
                            unselectedIconColor = InkTertiary,
                            unselectedTextColor = InkTertiary
                        ),
                        modifier = Modifier.testTag("tab_predict")
                    )
                    NavigationBarItem(
                        selected = uiState.activeTab == AppTab.HISTORY,
                        onClick = { viewModel.selectTab(AppTab.HISTORY) },
                        icon = {
                            Icon(
                                imageVector = if (uiState.activeTab == AppTab.HISTORY) {
                                    Icons.Rounded.History
                                } else {
                                    Icons.Outlined.History
                                },
                                contentDescription = stringResource(R.string.tab_history)
                            )
                        },
                        label = {
                            val label = if (uiState.prediction.totalRecords > 0) {
                                "${stringResource(R.string.tab_history)} (${uiState.prediction.totalRecords})"
                            } else {
                                stringResource(R.string.tab_history)
                            }
                            Text(text = label)
                        },
                        colors = NavigationBarItemDefaults.colors(
                            selectedIconColor = InkPrimary,
                            selectedTextColor = InkPrimary,
                            indicatorColor = SoftSurface,
                            unselectedIconColor = InkTertiary,
                            unselectedTextColor = InkTertiary
                        ),
                        modifier = Modifier.testTag("tab_history")
                    )
                    NavigationBarItem(
                        selected = uiState.activeTab == AppTab.LOCAL_AI,
                        onClick = { viewModel.selectTab(AppTab.LOCAL_AI) },
                        icon = {
                            Icon(
                                imageVector = if (uiState.activeTab == AppTab.LOCAL_AI) {
                                    Icons.Rounded.Psychology
                                } else {
                                    Icons.Outlined.Psychology
                                },
                                contentDescription = stringResource(R.string.tab_local_ai)
                            )
                        },
                        label = { Text(text = stringResource(R.string.tab_local_ai)) },
                        colors = NavigationBarItemDefaults.colors(
                            selectedIconColor = InkPrimary,
                            selectedTextColor = InkPrimary,
                            indicatorColor = SoftSurface,
                            unselectedIconColor = InkTertiary,
                            unselectedTextColor = InkTertiary
                        ),
                        modifier = Modifier.testTag("tab_local_ai")
                    )
                }
            }
        }
    ) { innerPadding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(PureWhite)
                .padding(innerPadding),
            contentAlignment = Alignment.TopCenter
        ) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .widthIn(max = 600.dp)
                    .padding(horizontal = 20.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                TopHeaderBar(
                    totalRecords = uiState.prediction.totalRecords,
                    activeEngine = uiState.activeEngine,
                    brainLevel = brainSnapshot.level,
                    onEngineClick = { showAiInfoDialog = true },
                    onManualAddClick = { showManualDialog = true },
                    onClearClick = { showClearDialog = true }
                )

                when (uiState.activeTab) {
                    AppTab.PREDICT -> {
                        PredictTabContent(
                            uiState = uiState,
                            onOpenHistory = { viewModel.selectTab(AppTab.HISTORY) },
                            onUploadClick = { launchPrimaryPicker() },
                            onFallbackUploadClick = { launchFallbackPicker() },
                            modifier = Modifier.weight(1f)
                        )
                    }

                    AppTab.HISTORY -> {
                        HistoryTab(
                            recordsNewestFirst = uiState.recordsNewestFirst,
                            prediction = uiState.prediction,
                            onDeleteRecord = { viewModel.deleteRecord(it) },
                            modifier = Modifier.weight(1f)
                        )
                    }

                    AppTab.LOCAL_AI -> {
                        LocalAiTab(
                            brainSnapshot = brainSnapshot,
                            ensembleSnapshot = ensembleSnapshot,
                            isBrainTraining = uiState.isBrainTraining,
                            brainTrainEpochCurrent = uiState.brainTrainEpochCurrent,
                            brainTrainEpochTotal = uiState.brainTrainEpochTotal,
                            brainTrainLiveLoss = uiState.brainTrainLiveLoss,
                            onTrainBrain = { viewModel.trainNeuralBrain(it) },
                            onResetBrain = { viewModel.resetNeuralBrain() },
                            backtestReport = backtestReport,
                            rngDiagnostics = rngDiagnostics,
                            prototypeReport = prototypeReport,
                            liveCaptureState = liveCaptureState,
                            hasOverlayPermission = hasOverlayPermission,
                            onRequestOverlayPermission = { requestOverlayPermission() },
                            onReshowOverlay = { ScreenCaptureService.refreshOverlay(context) },
                            onStartLiveCapture = { requestLiveCapture() },
                            onStopLiveCapture = { viewModel.stopLiveCapture() },
                            llmState = llmState,
                            totalRecords = uiState.prediction.totalRecords,
                            onDownloadModel = { viewModel.downloadQwenModel(it) },
                            onImportLocalModel = {
                                runCatching {
                                    modelFilePickerLauncher.launch(arrayOf("*/*"))
                                }.onFailure { viewModel.reportPickerError() }
                            },
                            onSelectBackend = { viewModel.setPreferredLlmBackend(it) },
                            onReloadModel = { viewModel.reloadLocalModel() },
                            onDeleteModel = { viewModel.deleteLocalModel() },
                            onCancel = { viewModel.cancelLlmTransferOrGeneration() },
                            onAnalyzeCurrentData = { viewModel.analyzeWithLocalLlm() },
                            onAskQuestion = { viewModel.askLocalLlm(it) },
                            modifier = Modifier.weight(1f)
                        )
                    }
                }
            }
        }
    }

    if (showClearDialog) {
        AlertDialog(
            onDismissRequest = { showClearDialog = false },
            containerColor = PureWhite,
            title = {
                Text(
                    text = stringResource(R.string.dialog_clear_title),
                    style = MaterialTheme.typography.titleLarge
                )
            },
            text = {
                Text(
                    text = stringResource(
                        R.string.dialog_clear_message,
                        uiState.prediction.totalRecords
                    ),
                    style = MaterialTheme.typography.bodyMedium
                )
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        showClearDialog = false
                        viewModel.clearAllRecords()
                    },
                    modifier = Modifier.testTag("confirm_clear_button")
                ) {
                    Text(
                        text = stringResource(R.string.action_confirm_clear),
                        color = BallRed,
                        fontWeight = FontWeight.SemiBold
                    )
                }
            },
            dismissButton = {
                TextButton(
                    onClick = { showClearDialog = false },
                    modifier = Modifier.testTag("cancel_clear_button")
                ) {
                    Text(
                        text = stringResource(R.string.action_cancel),
                        color = InkSecondary
                    )
                }
            }
        )
    }

    if (showManualDialog) {
        ManualAddDialog(
            defaultIssueNo = uiState.prediction.nextIssueNo.orEmpty(),
            defaultDateTime = uiState.prediction.nextDateTimeText.orEmpty(),
            onDismiss = { showManualDialog = false },
            onSelectOutcome = { outcome, issueNo, dt ->
                showManualDialog = false
                viewModel.addManualOutcome(outcome, issueNo, dt)
            }
        )
    }

    if (showAiInfoDialog) {
        AiStatusDialog(
            activeEngine = uiState.activeEngine,
            useNeuralPrediction = uiState.useNeuralPrediction,
            brainLevel = brainSnapshot.level,
            brainEpochs = brainSnapshot.totalTrainedEpochs,
            isLocalLlmReady = llmState.isReadyForInference,
            localLlmName = llmState.modelFileName,
            prediction = uiState.prediction,
            lastCloudError = uiState.lastCloudError,
            isProcessing = uiState.isProcessing,
            onToggleNeural = { viewModel.togglePredictionEngine(it) },
            onRetryCloud = {
                showAiInfoDialog = false
                viewModel.retryCloudPrediction()
            },
            onDismiss = { showAiInfoDialog = false }
        )
    }
}

@Composable
private fun PredictTabContent(
    uiState: MainUiState,
    onOpenHistory: () -> Unit,
    onUploadClick: () -> Unit,
    onFallbackUploadClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier.fillMaxWidth(),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .verticalScroll(rememberScrollState()),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Spacer(modifier = Modifier.height(6.dp))

            HeroPredictionCard(
                prediction = uiState.prediction,
                hasData = uiState.prediction.totalRecords > 0
            )

            Spacer(modifier = Modifier.height(14.dp))

            ProbabilityGrid(
                probabilities = uiState.prediction.probabilities,
                topOutcome = uiState.prediction.topPrediction.outcome,
                hasData = uiState.prediction.totalRecords > 0
            )

            Spacer(modifier = Modifier.height(12.dp))

            LatestRecordedStrip(
                latestRecord = uiState.prediction.latestRecord,
                onClick = onOpenHistory
            )

            if (!uiState.statusMessage.isNullOrBlank()) {
                Spacer(modifier = Modifier.height(8.dp))
                StatusMessageBanner(
                    statusMessage = uiState.statusMessage,
                    isError = uiState.isErrorStatus
                )
            }

            Spacer(modifier = Modifier.height(10.dp))
        }

        BottomActionArea(
            isProcessing = uiState.isProcessing,
            processedCount = uiState.processedCount,
            totalToProcess = uiState.totalToProcess,
            onUploadClick = onUploadClick,
            onFallbackUploadClick = onFallbackUploadClick
        )
    }
}

@Composable
private fun TopHeaderBar(
    totalRecords: Int,
    activeEngine: ActiveEngine,
    brainLevel: Int,
    onEngineClick: () -> Unit,
    onManualAddClick: () -> Unit,
    onClearClick: () -> Unit
) {
    val highlightChip = activeEngine == ActiveEngine.CLOUD_GEMINI || activeEngine == ActiveEngine.NEURAL_BRAIN
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(top = 8.dp, bottom = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Text(
                text = stringResource(R.string.app_name),
                style = MaterialTheme.typography.headlineMedium,
                color = InkPrimary
            )
            Surface(
                onClick = onEngineClick,
                color = if (highlightChip) BallBlueSoft else SoftSurface,
                shape = RoundedCornerShape(999.dp),
                border = BorderStroke(1.dp, if (highlightChip) BallBlueBorder else HairlineBorder),
                modifier = Modifier.testTag("ai_status_chip")
            ) {
                Text(
                    text = when (activeEngine) {
                        ActiveEngine.CLOUD_GEMINI -> stringResource(R.string.engine_cloud_gemini)
                        ActiveEngine.NEURAL_BRAIN -> stringResource(R.string.engine_neural_brain, brainLevel)
                        ActiveEngine.LOCAL_ADAPTIVE -> stringResource(R.string.engine_local_ai)
                    },
                    fontSize = 11.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = if (highlightChip) BallBlue else InkSecondary,
                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp)
                )
            }
        }

        Row(verticalAlignment = Alignment.CenterVertically) {
            IconButton(
                onClick = onManualAddClick,
                modifier = Modifier.testTag("manual_add_button")
            ) {
                Icon(
                    imageVector = Icons.Rounded.AddCircleOutline,
                    contentDescription = stringResource(R.string.cd_manual_add_button),
                    tint = InkPrimary,
                    modifier = Modifier.size(22.dp)
                )
            }
            if (totalRecords > 0) {
                IconButton(
                    onClick = onClearClick,
                    modifier = Modifier.testTag("clear_memory_button")
                ) {
                    Icon(
                        imageVector = Icons.Outlined.DeleteOutline,
                        contentDescription = stringResource(R.string.cd_clear_memory_button),
                        tint = InkSecondary,
                        modifier = Modifier.size(22.dp)
                    )
                }
            }
        }
    }
}

@Composable
private fun HeroPredictionCard(
    prediction: PredictionResult,
    hasData: Boolean
) {
    val topPrediction = prediction.topPrediction
    val accentColor = if (topPrediction.outcome.isBlue) BallBlue else BallRed
    val borderColor = if (hasData) {
        if (topPrediction.outcome.isBlue) BallBlueBorder else BallRedBorder
    } else {
        HairlineBorder
    }
    val softTint = if (hasData) {
        if (topPrediction.outcome.isBlue) BallBlueSoft else BallRedSoft
    } else {
        SoftSurface
    }

    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .testTag("hero_prediction_card"),
        shape = RoundedCornerShape(26.dp),
        color = PureWhite,
        border = BorderStroke(if (hasData) 2.dp else 1.dp, borderColor),
        shadowElevation = if (hasData) 2.dp else 0.dp
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 20.dp, vertical = 16.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Surface(
                shape = RoundedCornerShape(999.dp),
                color = softTint
            ) {
                Text(
                    text = if (hasData) {
                        stringResource(R.string.hero_label_top)
                    } else {
                        stringResource(R.string.hero_label_waiting)
                    },
                    fontSize = 12.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = if (hasData) accentColor else InkSecondary,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp)
                )
            }

            if (hasData) {
                Spacer(modifier = Modifier.height(6.dp))
                val refLine = buildString {
                    prediction.nextIssueNo?.let { append("预计 No.$it") }
                    prediction.nextDateTimeText?.let {
                        if (isNotEmpty()) append(" · ")
                        append(it.takeLast(8))
                    }
                }
                if (refLine.isNotEmpty()) {
                    Text(
                        text = refLine,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Medium,
                        color = InkSecondary
                    )
                }
            }

            Spacer(modifier = Modifier.height(10.dp))

            AnimatedContent(
                targetState = topPrediction,
                transitionSpec = { fadeIn() togetherWith fadeOut() },
                label = "hero_outcome_transition"
            ) { item ->
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(18.dp)
                ) {
                    LadderBallBadge(
                        outcome = item.outcome,
                        size = 76.dp
                    )
                    Column(horizontalAlignment = Alignment.Start) {
                        Text(
                            text = outcomeLabel(item.outcome),
                            fontSize = 26.sp,
                            fontWeight = FontWeight.Bold,
                            color = InkPrimary
                        )
                        Text(
                            text = item.formattedPercent,
                            fontSize = 38.sp,
                            fontWeight = FontWeight.ExtraBold,
                            letterSpacing = (-1).sp,
                            color = if (hasData) {
                                if (item.outcome.isBlue) BallBlue else BallRed
                            } else {
                                InkSecondary
                            },
                            style = MaterialTheme.typography.headlineLarge.copy(
                                fontFeatureSettings = "tnum"
                            )
                        )
                    }
                }
            }

            if (!hasData) {
                Spacer(modifier = Modifier.height(6.dp))
                Text(
                    text = stringResource(R.string.hero_hint_empty),
                    style = MaterialTheme.typography.bodySmall,
                    color = InkSecondary,
                    textAlign = TextAlign.Center
                )
            }
        }
    }
}

@Composable
private fun ProbabilityGrid(
    probabilities: List<OutcomeProbability>,
    topOutcome: LadderOutcome,
    hasData: Boolean
) {
    val firstRow = probabilities.take(2)
    val secondRow = probabilities.drop(2).take(2)

    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            firstRow.forEach { item ->
                ProbabilityItemCard(
                    item = item,
                    isHighest = hasData && item.outcome == topOutcome,
                    modifier = Modifier.weight(1f)
                )
            }
        }
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            secondRow.forEach { item ->
                ProbabilityItemCard(
                    item = item,
                    isHighest = hasData && item.outcome == topOutcome,
                    modifier = Modifier.weight(1f)
                )
            }
        }
    }
}

@Composable
private fun ProbabilityItemCard(
    item: OutcomeProbability,
    isHighest: Boolean,
    modifier: Modifier = Modifier
) {
    val accent = if (item.outcome.isBlue) BallBlue else BallRed
    val borderColor = if (isHighest) {
        if (item.outcome.isBlue) BallBlueBorder else BallRedBorder
    } else {
        HairlineBorder
    }
    val softTint = if (item.outcome.isBlue) BallBlueSoft else BallRedSoft

    val animatedFraction by animateFloatAsState(
        targetValue = item.fraction.coerceIn(0f, 1f),
        animationSpec = spring(
            dampingRatio = Spring.DampingRatioNoBouncy,
            stiffness = Spring.StiffnessMediumLow
        ),
        label = "prob_bar_${item.outcome.code}"
    )

    Surface(
        modifier = modifier.testTag("prob_card_${item.outcome.code.lowercase()}"),
        shape = RoundedCornerShape(20.dp),
        color = PureWhite,
        border = BorderStroke(if (isHighest) 1.5.dp else 1.dp, borderColor),
        shadowElevation = if (isHighest) 1.dp else 0.dp
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(14.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    LadderBallBadge(
                        outcome = item.outcome,
                        size = 42.dp
                    )
                    Text(
                        text = outcomeLabel(item.outcome),
                        fontSize = 17.sp,
                        fontWeight = FontWeight.Bold,
                        color = InkPrimary
                    )
                }

                if (isHighest) {
                    Surface(
                        color = softTint,
                        shape = RoundedCornerShape(999.dp)
                    ) {
                        Text(
                            text = stringResource(R.string.badge_highest),
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Bold,
                            color = accent,
                            modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp)
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.height(10.dp))

            Text(
                text = item.formattedPercent,
                fontSize = 26.sp,
                fontWeight = FontWeight.Bold,
                color = if (isHighest) accent else InkPrimary,
                style = MaterialTheme.typography.headlineMedium.copy(
                    fontFeatureSettings = "tnum"
                )
            )

            Spacer(modifier = Modifier.height(8.dp))

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(6.dp)
                    .clip(CircleShape)
                    .background(TrackBackground)
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth(animatedFraction)
                        .height(6.dp)
                        .clip(CircleShape)
                        .background(accent)
                )
            }
        }
    }
}

@Composable
private fun LatestRecordedStrip(
    latestRecord: LadderRecord?,
    onClick: () -> Unit
) {
    Surface(
        onClick = onClick,
        modifier = Modifier
            .fillMaxWidth()
            .testTag("latest_record_strip"),
        shape = RoundedCornerShape(16.dp),
        color = SoftSurface,
        border = BorderStroke(1.dp, HairlineBorder)
    ) {
        if (latestRecord == null || latestRecord.outcome == null) {
            Text(
                text = stringResource(R.string.latest_recorded_empty),
                style = MaterialTheme.typography.bodySmall,
                color = InkSecondary,
                modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp),
                textAlign = TextAlign.Center
            )
        } else {
            val outcome = latestRecord.outcome!!
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 12.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier.weight(1f)
                ) {
                    LadderBallBadge(outcome = outcome, size = 34.dp)
                    Column {
                        Text(
                            text = "${stringResource(R.string.latest_recorded_label)} · ${outcome.label} ${
                                if (latestRecord.issueNo.isNotBlank()) "No.${latestRecord.issueNo}" else ""
                            }".trim(),
                            fontSize = 12.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = InkPrimary,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = latestRecord.dateTimeText,
                            fontSize = 11.sp,
                            color = InkSecondary
                        )
                    }
                }
                Text(
                    text = stringResource(R.string.latest_recorded_tap_hint),
                    fontSize = 11.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = BallBlue
                )
            }
        }
    }
}

@Composable
private fun StatusMessageBanner(
    statusMessage: String,
    isError: Boolean
) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(14.dp),
        color = if (isError) BallRedSoft else SoftSurface,
        border = BorderStroke(1.dp, if (isError) BallRedBorder else HairlineBorder)
    ) {
        Text(
            text = statusMessage,
            style = MaterialTheme.typography.bodySmall,
            color = if (isError) BallRed else InkPrimary,
            textAlign = TextAlign.Center,
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp)
        )
    }
}

@Composable
private fun BottomActionArea(
    isProcessing: Boolean,
    processedCount: Int,
    totalToProcess: Int,
    onUploadClick: () -> Unit,
    onFallbackUploadClick: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(PureWhite)
            .padding(top = 4.dp, bottom = 6.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Button(
            onClick = onUploadClick,
            enabled = !isProcessing,
            shape = RoundedCornerShape(18.dp),
            colors = ButtonDefaults.buttonColors(
                containerColor = InkPrimary,
                contentColor = PureWhite,
                disabledContainerColor = SoftSurface,
                disabledContentColor = InkSecondary
            ),
            modifier = Modifier
                .fillMaxWidth()
                .height(52.dp)
                .testTag("upload_screenshots_button")
        ) {
            if (isProcessing) {
                CircularProgressIndicator(
                    modifier = Modifier.size(19.dp),
                    strokeWidth = 2.2.dp,
                    color = InkPrimary
                )
                Spacer(modifier = Modifier.width(10.dp))
                Text(
                    text = if (totalToProcess > 0) {
                        stringResource(
                            R.string.action_processing_progress,
                            processedCount,
                            totalToProcess
                        )
                    } else {
                        stringResource(R.string.action_processing)
                    },
                    fontSize = 15.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = InkPrimary
                )
            } else {
                Icon(
                    imageVector = Icons.Rounded.PhotoLibrary,
                    contentDescription = stringResource(R.string.cd_upload_screenshots_button),
                    modifier = Modifier.size(20.dp)
                )
                Spacer(modifier = Modifier.width(10.dp))
                Text(
                    text = stringResource(R.string.action_upload_screenshots),
                    fontSize = 16.sp,
                    fontWeight = FontWeight.SemiBold
                )
            }
        }

        if (!isProcessing) {
            TextButton(
                onClick = onFallbackUploadClick,
                modifier = Modifier.testTag("fallback_picker_button")
            ) {
                Text(
                    text = stringResource(R.string.action_fallback_picker),
                    fontSize = 12.sp,
                    color = InkSecondary
                )
            }
        } else {
            Spacer(modifier = Modifier.height(8.dp))
        }

        Text(
            text = stringResource(R.string.status_rng_disclaimer),
            style = MaterialTheme.typography.labelSmall,
            color = InkTertiary,
            textAlign = TextAlign.Center
        )
    }
}

@Composable
private fun AiStatusDialog(
    activeEngine: ActiveEngine,
    useNeuralPrediction: Boolean,
    brainLevel: Int,
    brainEpochs: Int,
    isLocalLlmReady: Boolean,
    localLlmName: String?,
    prediction: PredictionResult,
    lastCloudError: String?,
    isProcessing: Boolean,
    onToggleNeural: (Boolean) -> Unit,
    onRetryCloud: () -> Unit,
    onDismiss: () -> Unit
) {
    val engineName = when (activeEngine) {
        ActiveEngine.CLOUD_GEMINI -> stringResource(R.string.engine_cloud_gemini)
        ActiveEngine.NEURAL_BRAIN -> stringResource(R.string.engine_neural_brain, brainLevel)
        ActiveEngine.LOCAL_ADAPTIVE -> stringResource(R.string.engine_local_ai)
    }

    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = PureWhite,
        title = {
            Text(
                text = stringResource(R.string.dialog_ai_title),
                style = MaterialTheme.typography.titleLarge
            )
        },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(
                    text = stringResource(R.string.dialog_ai_engine, engineName),
                    style = MaterialTheme.typography.bodyMedium,
                    color = InkPrimary,
                    fontWeight = FontWeight.SemiBold
                )
                Text(
                    text = "内置 GRU 神经网络：Lv.$brainLevel（累计训练 $brainEpochs 轮，权重持久化保存在手机）",
                    style = MaterialTheme.typography.bodySmall,
                    color = BallBlue
                )
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    TextButton(
                        onClick = { onToggleNeural(true) },
                        modifier = Modifier.testTag("switch_neural_button")
                    ) {
                        Text(
                            text = if (useNeuralPrediction) "✓ 神经AI预测" else "切到神经AI",
                            color = if (useNeuralPrediction) BallBlue else InkSecondary,
                            fontWeight = FontWeight.SemiBold,
                            fontSize = 12.sp
                        )
                    }
                    TextButton(
                        onClick = { onToggleNeural(false) },
                        modifier = Modifier.testTag("switch_stat_button")
                    ) {
                        Text(
                            text = if (!useNeuralPrediction) "✓ 统计基线" else "切到统计基线",
                            color = if (!useNeuralPrediction) BallBlue else InkSecondary,
                            fontWeight = FontWeight.SemiBold,
                            fontSize = 12.sp
                        )
                    }
                }
                Text(
                    text = if (isLocalLlmReady) {
                        "可选对话大模型：已就绪（${localLlmName ?: "Qwen3-0.6B"}）"
                    } else {
                        "可选对话大模型：未下载（可在「AI大脑」页按需安装）"
                    },
                    style = MaterialTheme.typography.bodySmall,
                    color = if (isLocalLlmReady) BallBlue else InkSecondary
                )
                Text(
                    text = stringResource(R.string.dialog_ai_memory, prediction.totalRecords),
                    style = MaterialTheme.typography.bodySmall,
                    color = InkPrimary
                )
                val backtestRate = prediction.formattedBacktestRate
                if (backtestRate != null) {
                    Text(
                        text = stringResource(
                            R.string.dialog_ai_backtest,
                            backtestRate,
                            prediction.backtestSampleCount
                        ),
                        style = MaterialTheme.typography.bodySmall,
                        color = InkPrimary
                    )
                } else {
                    Text(
                        text = stringResource(R.string.dialog_ai_backtest_pending),
                        style = MaterialTheme.typography.bodySmall,
                        color = InkSecondary
                    )
                }
                Text(
                    text = if (!lastCloudError.isNullOrBlank()) {
                        stringResource(R.string.dialog_ai_last_error, lastCloudError)
                    } else {
                        stringResource(R.string.dialog_ai_cloud_ok)
                    },
                    style = MaterialTheme.typography.bodySmall,
                    color = if (!lastCloudError.isNullOrBlank()) BallRed else BallBlue
                )
                Text(
                    text = stringResource(R.string.dialog_ai_cloud_note),
                    style = MaterialTheme.typography.labelSmall,
                    color = InkSecondary
                )
            }
        },
        confirmButton = {
            if (prediction.totalRecords > 0) {
                TextButton(
                    onClick = onRetryCloud,
                    enabled = !isProcessing,
                    modifier = Modifier.testTag("retry_cloud_ai_button")
                ) {
                    Text(
                        text = stringResource(R.string.action_retry_cloud_ai),
                        color = BallBlue,
                        fontWeight = FontWeight.SemiBold
                    )
                }
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text(
                    text = stringResource(R.string.action_close),
                    color = InkSecondary
                )
            }
        }
    )
}

@Composable
private fun ManualAddDialog(
    defaultIssueNo: String,
    defaultDateTime: String,
    onDismiss: () -> Unit,
    onSelectOutcome: (LadderOutcome, String, String) -> Unit
) {
    var issueNo by remember(defaultIssueNo) { mutableStateOf(defaultIssueNo) }
    var dateTimeText by remember(defaultDateTime) { mutableStateOf(defaultDateTime) }

    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = PureWhite,
        title = {
            Text(
                text = stringResource(R.string.dialog_manual_title),
                style = MaterialTheme.typography.titleLarge
            )
        },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text(
                    text = stringResource(R.string.dialog_manual_hint),
                    style = MaterialTheme.typography.bodySmall,
                    color = InkSecondary
                )
                OutlinedTextField(
                    value = issueNo,
                    onValueChange = { issueNo = it },
                    label = { Text(stringResource(R.string.field_issue_no)) },
                    singleLine = true,
                    modifier = Modifier
                        .fillMaxWidth()
                        .testTag("manual_issue_input")
                )
                OutlinedTextField(
                    value = dateTimeText,
                    onValueChange = { dateTimeText = it },
                    label = { Text(stringResource(R.string.field_date_time)) },
                    singleLine = true,
                    modifier = Modifier
                        .fillMaxWidth()
                        .testTag("manual_datetime_input")
                )
                val outcomes = LadderOutcome.entries
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    outcomes.take(2).forEach { outcome ->
                        ManualOutcomeTile(
                            outcome = outcome,
                            onClick = { onSelectOutcome(outcome, issueNo, dateTimeText) },
                            modifier = Modifier.weight(1f)
                        )
                    }
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    outcomes.drop(2).forEach { outcome ->
                        ManualOutcomeTile(
                            outcome = outcome,
                            onClick = { onSelectOutcome(outcome, issueNo, dateTimeText) },
                            modifier = Modifier.weight(1f)
                        )
                    }
                }
            }
        },
        confirmButton = {},
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text(
                    text = stringResource(R.string.action_cancel),
                    color = InkSecondary
                )
            }
        }
    )
}

@Composable
private fun ManualOutcomeTile(
    outcome: LadderOutcome,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        modifier = modifier
            .clip(RoundedCornerShape(18.dp))
            .clickable(onClick = onClick)
            .testTag("manual_outcome_${outcome.code.lowercase()}"),
        shape = RoundedCornerShape(18.dp),
        color = SoftSurface,
        border = BorderStroke(1.dp, HairlineBorder)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(vertical = 12.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            LadderBallBadge(outcome = outcome, size = 44.dp)
            Text(
                text = outcomeLabel(outcome),
                fontSize = 14.sp,
                fontWeight = FontWeight.SemiBold,
                color = InkPrimary
            )
        }
    }
}

@Composable
private fun outcomeLabel(outcome: LadderOutcome): String = when (outcome) {
    LadderOutcome.BLUE_3 -> stringResource(R.string.outcome_blue_3)
    LadderOutcome.RED_3 -> stringResource(R.string.outcome_red_3)
    LadderOutcome.BLUE_4 -> stringResource(R.string.outcome_blue_4)
    LadderOutcome.RED_4 -> stringResource(R.string.outcome_red_4)
}
