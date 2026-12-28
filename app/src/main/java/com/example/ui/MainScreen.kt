package com.example.ui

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
import androidx.compose.foundation.layout.navigationBarsPadding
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
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material.icons.rounded.AddCircleOutline
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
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
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.R
import com.example.data.LadderOutcome
import com.example.domain.CloudAiStatus
import com.example.domain.OutcomeProbability
import com.example.ui.components.LadderBallBadge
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
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()
    var showClearDialog by remember { mutableStateOf(false) }
    var showManualDialog by remember { mutableStateOf(false) }

    // 主选择器：零权限 Android Photo Picker（安全限制单次最多 50 张，避免部分三星系统超出系统上限异常）
    val photoPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickMultipleVisualMedia(maxItems = 50)
    ) { uris ->
        if (uris.isNotEmpty()) {
            viewModel.processScreenshots(uris)
        }
    }

    // 备用选择器：零权限系统相册/文件多选（兼容所有三星 One UI / 文件管理器）
    val fallbackPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetMultipleContents()
    ) { uris ->
        if (uris.isNotEmpty()) {
            viewModel.processScreenshots(uris)
        }
    }

    fun launchPrimaryPicker() {
        runCatching {
            photoPickerLauncher.launch(
                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
            )
        }.onFailure {
            runCatching { fallbackPickerLauncher.launch("image/*") }
                .onFailure { viewModel.reportPickerError() }
        }
    }

    fun launchFallbackPicker() {
        runCatching { fallbackPickerLauncher.launch("image/*") }
            .onFailure { viewModel.reportPickerError() }
    }

    Scaffold(
        containerColor = PureWhite,
        contentWindowInsets = WindowInsets.safeDrawing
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
                    onManualAddClick = { showManualDialog = true },
                    onClearClick = { showClearDialog = true }
                )

                Column(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth()
                        .verticalScroll(rememberScrollState()),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Spacer(modifier = Modifier.height(12.dp))

                    HeroPredictionCard(
                        topPrediction = uiState.prediction.topPrediction,
                        hasData = uiState.prediction.totalRecords > 0
                    )

                    Spacer(modifier = Modifier.height(20.dp))

                    ProbabilityGrid(
                        probabilities = uiState.prediction.probabilities,
                        topOutcome = uiState.prediction.topPrediction.outcome,
                        hasData = uiState.prediction.totalRecords > 0
                    )

                    Spacer(modifier = Modifier.height(16.dp))

                    val latestTime = uiState.prediction.latestDateTime
                    if (uiState.statusMessage != null || latestTime != null) {
                        StatusStrip(
                            statusMessage = uiState.statusMessage,
                            isError = uiState.isErrorStatus,
                            latestTime = latestTime
                        )
                    }

                    Spacer(modifier = Modifier.height(16.dp))
                }

                BottomActionArea(
                    isProcessing = uiState.isProcessing,
                    processedCount = uiState.processedCount,
                    totalToProcess = uiState.totalToProcess,
                    isCloudAiReady = uiState.cloudAiStatus is CloudAiStatus.Ready,
                    onUploadClick = { launchPrimaryPicker() },
                    onFallbackUploadClick = { launchFallbackPicker() }
                )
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
            onDismiss = { showManualDialog = false },
            onSelectOutcome = { outcome ->
                showManualDialog = false
                viewModel.addManualOutcome(outcome)
            }
        )
    }
}

@Composable
private fun TopHeaderBar(
    totalRecords: Int,
    onManualAddClick: () -> Unit,
    onClearClick: () -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(top = 12.dp, bottom = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Text(
                text = stringResource(R.string.app_name),
                style = MaterialTheme.typography.headlineMedium,
                color = InkPrimary
            )
            Surface(
                color = SoftSurface,
                shape = RoundedCornerShape(999.dp),
                border = BorderStroke(1.dp, HairlineBorder)
            ) {
                Text(
                    text = if (totalRecords > 0) {
                        stringResource(R.string.header_memory_count, totalRecords)
                    } else {
                        stringResource(R.string.header_memory_empty)
                    },
                    style = MaterialTheme.typography.bodySmall,
                    color = InkSecondary,
                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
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
    topPrediction: OutcomeProbability,
    hasData: Boolean
) {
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
        shape = RoundedCornerShape(28.dp),
        color = PureWhite,
        border = BorderStroke(if (hasData) 2.dp else 1.dp, borderColor),
        shadowElevation = if (hasData) 2.dp else 0.dp
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 20.dp, vertical = 18.dp),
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
                    fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = if (hasData) accentColor else InkSecondary,
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 5.dp)
                )
            }

            Spacer(modifier = Modifier.height(14.dp))

            AnimatedContent(
                targetState = topPrediction,
                transitionSpec = { fadeIn() togetherWith fadeOut() },
                label = "hero_outcome_transition"
            ) { prediction ->
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    LadderBallBadge(
                        outcome = prediction.outcome,
                        size = 84.dp
                    )

                    Spacer(modifier = Modifier.height(10.dp))

                    Text(
                        text = outcomeLabel(prediction.outcome),
                        fontSize = 26.sp,
                        fontWeight = FontWeight.Bold,
                        color = InkPrimary
                    )

                    Spacer(modifier = Modifier.height(4.dp))

                    Text(
                        text = prediction.formattedPercent,
                        fontSize = 42.sp,
                        fontWeight = FontWeight.ExtraBold,
                        letterSpacing = (-1).sp,
                        color = if (hasData) {
                            if (prediction.outcome.isBlue) BallBlue else BallRed
                        } else {
                            InkSecondary
                        },
                        style = MaterialTheme.typography.headlineLarge.copy(
                            fontFeatureSettings = "tnum"
                        )
                    )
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
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp)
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
            horizontalArrangement = Arrangement.spacedBy(12.dp)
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
        shape = RoundedCornerShape(22.dp),
        color = PureWhite,
        border = BorderStroke(if (isHighest) 1.5.dp else 1.dp, borderColor),
        shadowElevation = if (isHighest) 1.dp else 0.dp
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(16.dp)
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
                        size = 44.dp
                    )
                    Text(
                        text = outcomeLabel(item.outcome),
                        fontSize = 18.sp,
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
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Bold,
                            color = accent,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.height(14.dp))

            Text(
                text = item.formattedPercent,
                fontSize = 28.sp,
                fontWeight = FontWeight.Bold,
                color = if (isHighest) accent else InkPrimary,
                style = MaterialTheme.typography.headlineMedium.copy(
                    fontFeatureSettings = "tnum"
                )
            )

            Spacer(modifier = Modifier.height(10.dp))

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
private fun StatusStrip(
    statusMessage: String?,
    isError: Boolean,
    latestTime: String?
) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(16.dp),
        color = SoftSurface,
        border = BorderStroke(1.dp, HairlineBorder)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            if (!statusMessage.isNullOrBlank()) {
                Text(
                    text = statusMessage,
                    style = MaterialTheme.typography.bodySmall,
                    color = if (isError) BallRed else InkPrimary,
                    textAlign = TextAlign.Center
                )
            }
            if (!latestTime.isNullOrBlank()) {
                Text(
                    text = stringResource(R.string.status_latest_time, latestTime),
                    style = MaterialTheme.typography.labelSmall,
                    color = InkSecondary,
                    textAlign = TextAlign.Center
                )
            }
        }
    }
}

@Composable
private fun BottomActionArea(
    isProcessing: Boolean,
    processedCount: Int,
    totalToProcess: Int,
    isCloudAiReady: Boolean,
    onUploadClick: () -> Unit,
    onFallbackUploadClick: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(PureWhite)
            .navigationBarsPadding()
            .padding(top = 6.dp, bottom = 12.dp),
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
                .height(54.dp)
                .testTag("upload_screenshots_button")
        ) {
            if (isProcessing) {
                CircularProgressIndicator(
                    modifier = Modifier.size(20.dp),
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

        if (isCloudAiReady) {
            Text(
                text = stringResource(R.string.status_cloud_ai_ready),
                style = MaterialTheme.typography.labelSmall,
                color = InkTertiary,
                textAlign = TextAlign.Center
            )
            Spacer(modifier = Modifier.height(2.dp))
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
private fun ManualAddDialog(
    onDismiss: () -> Unit,
    onSelectOutcome: (LadderOutcome) -> Unit
) {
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
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Text(
                    text = stringResource(R.string.dialog_manual_hint),
                    style = MaterialTheme.typography.bodySmall,
                    color = InkSecondary
                )
                val outcomes = LadderOutcome.entries
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    outcomes.take(2).forEach { outcome ->
                        ManualOutcomeTile(
                            outcome = outcome,
                            onClick = { onSelectOutcome(outcome) },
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
                            onClick = { onSelectOutcome(outcome) },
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
                .padding(vertical = 14.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            LadderBallBadge(outcome = outcome, size = 48.dp)
            Text(
                text = outcomeLabel(outcome),
                fontSize = 15.sp,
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
