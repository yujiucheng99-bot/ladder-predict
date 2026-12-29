package com.example.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.RestartAlt
import androidx.compose.material.icons.rounded.AutoGraph
import androidx.compose.material.icons.rounded.Psychology
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.R
import com.example.ai.EnsembleSnapshot
import com.example.ai.NeuralBrainSnapshot
import com.example.ui.theme.BallBlue
import com.example.ui.theme.BallBlueBorder
import com.example.ui.theme.BallBlueSoft
import com.example.ui.theme.HairlineBorder
import com.example.ui.theme.InkPrimary
import com.example.ui.theme.InkSecondary
import com.example.ui.theme.InkTertiary
import com.example.ui.theme.PureWhite
import com.example.ui.theme.SoftSurface
import com.example.ui.theme.TrackBackground
import java.util.Locale

@Composable
fun NeuralBrainCard(
    snapshot: NeuralBrainSnapshot,
    totalRecords: Int,
    isTraining: Boolean,
    trainEpochCurrent: Int,
    trainEpochTotal: Int,
    liveLoss: Float?,
    onTrainClick: (epochs: Int) -> Unit,
    onResetClick: () -> Unit,
    ensembleSnapshot: EnsembleSnapshot? = null,
    modifier: Modifier = Modifier
) {
    Surface(
        modifier = modifier
            .fillMaxWidth()
            .testTag("neural_brain_card"),
        shape = RoundedCornerShape(22.dp),
        color = PureWhite,
        border = BorderStroke(1.5.dp, BallBlueBorder)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            // 顶部：标题 + AI 成长等级 + 重置按钮
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier.weight(1f)
                ) {
                    Box(
                        modifier = Modifier
                            .size(40.dp)
                            .clip(CircleShape)
                            .background(BallBlueSoft),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Psychology,
                            contentDescription = null,
                            tint = BallBlue,
                            modifier = Modifier.size(23.dp)
                        )
                    }
                    Column {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            Text(
                                text = stringResource(R.string.brain_card_title),
                                fontSize = 16.sp,
                                fontWeight = FontWeight.Bold,
                                color = InkPrimary
                            )
                            Surface(
                                color = BallBlueSoft,
                                shape = RoundedCornerShape(999.dp)
                            ) {
                                Text(
                                    text = "Lv.${snapshot.level} ${snapshot.levelTitle}",
                                    fontSize = 10.sp,
                                    fontWeight = FontWeight.Bold,
                                    color = BallBlue,
                                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp)
                                )
                            }
                        }
                        Text(
                            text = if (ensembleSnapshot != null) {
                                stringResource(
                                    R.string.brain_ensemble_subtitle,
                                    ensembleSnapshot.memberCount,
                                    ensembleSnapshot.totalParameterCount,
                                    ensembleSnapshot.poolMode,
                                    String.format(Locale.US, "%.2f", ensembleSnapshot.optimalTemperature),
                                    ensembleSnapshot.shrinkagePercent
                                )
                            } else {
                                stringResource(
                                    R.string.brain_card_subtitle,
                                    snapshot.parameterCount
                                )
                            },
                            fontSize = 11.sp,
                            color = InkSecondary
                        )
                    }
                }

                IconButton(
                    onClick = onResetClick,
                    enabled = !isTraining,
                    modifier = Modifier.testTag("reset_brain_button")
                ) {
                    Icon(
                        imageVector = Icons.Outlined.RestartAlt,
                        contentDescription = stringResource(R.string.cd_reset_brain_button),
                        tint = InkSecondary,
                        modifier = Modifier.size(21.dp)
                    )
                }
            }

            // 关键成长指标网格
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                MetricBox(
                    label = stringResource(R.string.brain_metric_epochs),
                    value = "${snapshot.totalTrainedEpochs} 轮",
                    modifier = Modifier.weight(1f)
                )
                MetricBox(
                    label = stringResource(R.string.brain_metric_fed),
                    value = "$totalRecords 期",
                    modifier = Modifier.weight(1f)
                )
                MetricBox(
                    label = stringResource(R.string.brain_metric_loss),
                    value = liveLoss?.let { String.format(Locale.US, "%.3f", it) }
                        ?: snapshot.lastLoss?.let { String.format(Locale.US, "%.3f", it) }
                        ?: "—",
                    modifier = Modifier.weight(1f)
                )
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                MetricBox(
                    label = stringResource(R.string.brain_metric_train_acc),
                    value = snapshot.formattedTrainAccuracy ?: "待训练",
                    modifier = Modifier.weight(1f)
                )
                MetricBox(
                    label = stringResource(R.string.brain_metric_val_acc),
                    value = snapshot.formattedValidationAccuracy ?: "需≥15期",
                    highlight = snapshot.validationAccuracyTenths?.let { it > 250 } == true,
                    modifier = Modifier.weight(1f)
                )
                MetricBox(
                    label = stringResource(R.string.brain_metric_online),
                    value = if (snapshot.onlineAttempts > 0) {
                        "${snapshot.onlineHits}/${snapshot.onlineAttempts}"
                    } else {
                        "待验证"
                    },
                    modifier = Modifier.weight(1f)
                )
            }

            // 训练损失下降曲线
            if (snapshot.lossHistory.size >= 2) {
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.AutoGraph,
                                contentDescription = null,
                                tint = BallBlue,
                                modifier = Modifier.size(14.dp)
                            )
                            Text(
                                text = stringResource(R.string.brain_loss_chart_title),
                                fontSize = 11.sp,
                                fontWeight = FontWeight.SemiBold,
                                color = InkSecondary
                            )
                        }
                        Text(
                            text = stringResource(R.string.brain_loss_chart_hint),
                            fontSize = 10.sp,
                            color = InkTertiary
                        )
                    }
                    LossLineChart(
                        points = snapshot.lossHistory,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(72.dp)
                            .clip(RoundedCornerShape(12.dp))
                            .background(SoftSurface)
                            .padding(horizontal = 10.dp, vertical = 8.dp)
                    )
                }
            }

            // 15 脑（8 大家族）并行投票权重分布（3行 × 5列满格对称）
            if (ensembleSnapshot != null && ensembleSnapshot.memberStats.isNotEmpty()) {
                Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
                    Text(
                        text = stringResource(
                            R.string.brain_ensemble_members_title,
                            ensembleSnapshot.memberCount,
                            ensembleSnapshot.beatingRandomCount
                        ),
                        fontSize = 10.5.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = InkSecondary
                    )
                    ensembleSnapshot.memberStats.chunked(5).forEach { rowItems ->
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(5.dp)
                        ) {
                            rowItems.forEach { m ->
                                val beatsRandom = m.valLogLoss != null && m.valLogLoss < 1.3863f
                                Surface(
                                    color = if (beatsRandom) BallBlueSoft else SoftSurface,
                                    shape = RoundedCornerShape(8.dp),
                                    border = BorderStroke(
                                        1.dp,
                                        if (beatsRandom) BallBlueBorder else HairlineBorder
                                    ),
                                    modifier = Modifier.weight(1f)
                                ) {
                                    Column(
                                        modifier = Modifier.padding(horizontal = 3.dp, vertical = 5.dp),
                                        horizontalAlignment = Alignment.CenterHorizontally
                                    ) {
                                        Text(
                                            text = "${m.weightPercent}%",
                                            fontSize = 10.5.sp,
                                            fontWeight = FontWeight.Bold,
                                            color = BallBlue,
                                            maxLines = 1
                                        )
                                        Text(
                                            text = if (m.name.length > 3) m.name.take(2) else m.name,
                                            fontSize = 8.5.sp,
                                            color = InkSecondary,
                                            maxLines = 1
                                        )
                                        Text(
                                            text = m.valLogLoss?.let { String.format(Locale.US, "%.2f", it) } ?: "—",
                                            fontSize = 8.5.sp,
                                            color = if (beatsRandom) BallBlue else InkTertiary,
                                            maxLines = 1
                                        )
                                    }
                                }
                            }
                            repeat((5 - rowItems.size).coerceAtLeast(0)) {
                                Spacer(modifier = Modifier.weight(1f))
                            }
                        }
                    }

                    val gainBits = ensembleSnapshot.infoGainBits
                    val hasGain = gainBits != null && gainBits > 0f
                    Surface(
                        color = if (hasGain) BallBlueSoft else SoftSurface,
                        shape = RoundedCornerShape(10.dp),
                        border = BorderStroke(1.dp, if (hasGain) BallBlueBorder else HairlineBorder),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text(
                            text = stringResource(
                                R.string.brain_ensemble_meta_summary,
                                ensembleSnapshot.ensembleValLogLoss?.let { String.format(Locale.US, "%.3f", it) } ?: "—",
                                gainBits?.let { String.format(Locale.US, "%+.3f", it) } ?: "—",
                                ensembleSnapshot.poolMode
                            ),
                            fontSize = 10.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = if (hasGain) BallBlue else InkSecondary,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)
                        )
                    }
                }
            }


            // 训练中进度条
            if (isTraining) {
                val fraction = if (trainEpochTotal > 0) {
                    (trainEpochCurrent.toFloat() / trainEpochTotal.toFloat()).coerceIn(0f, 1f)
                } else {
                    0f
                }
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    LinearProgressIndicator(
                        progress = { fraction },
                        color = BallBlue,
                        trackColor = TrackBackground,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(6.dp)
                            .clip(CircleShape)
                    )
                    Text(
                        text = stringResource(
                            R.string.brain_training_progress,
                            trainEpochCurrent,
                            trainEpochTotal,
                            liveLoss?.let { String.format(Locale.US, "%.3f", it) } ?: "…"
                        ),
                        fontSize = 11.sp,
                        color = BallBlue,
                        fontWeight = FontWeight.Medium
                    )
                }
            }

            // 训练操作按钮
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Button(
                    onClick = { onTrainClick(30) },
                    enabled = !isTraining && totalRecords >= 2,
                    shape = RoundedCornerShape(14.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = InkPrimary,
                        contentColor = PureWhite
                    ),
                    modifier = Modifier
                        .weight(1f)
                        .height(48.dp)
                        .testTag("train_brain_30_button")
                ) {
                    Text(
                        text = if (totalRecords >= 2) {
                            stringResource(R.string.brain_action_train_30)
                        } else {
                            stringResource(R.string.brain_need_2_records)
                        },
                        fontSize = 13.sp,
                        fontWeight = FontWeight.SemiBold
                    )
                }

                OutlinedButton(
                    onClick = { onTrainClick(120) },
                    enabled = !isTraining && totalRecords >= 2,
                    shape = RoundedCornerShape(14.dp),
                    border = BorderStroke(1.dp, BallBlueBorder),
                    modifier = Modifier
                        .height(48.dp)
                        .testTag("train_brain_60_button")
                ) {
                    Text(
                        text = stringResource(R.string.brain_action_train_60),
                        fontSize = 13.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = if (!isTraining && totalRecords >= 2) BallBlue else InkTertiary
                    )
                }
            }

            Text(
                text = stringResource(R.string.brain_honest_note),
                style = MaterialTheme.typography.labelSmall,
                color = InkTertiary
            )
        }
    }
}

@Composable
private fun MetricBox(
    label: String,
    value: String,
    highlight: Boolean = false,
    modifier: Modifier = Modifier
) {
    Surface(
        modifier = modifier,
        shape = RoundedCornerShape(12.dp),
        color = if (highlight) BallBlueSoft else SoftSurface,
        border = BorderStroke(1.dp, if (highlight) BallBlueBorder else HairlineBorder)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 8.dp, vertical = 8.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Text(
                text = value,
                fontSize = 14.sp,
                fontWeight = FontWeight.Bold,
                color = if (highlight) BallBlue else InkPrimary,
                maxLines = 1
            )
            Spacer(modifier = Modifier.height(2.dp))
            Text(
                text = label,
                fontSize = 10.sp,
                color = InkSecondary,
                maxLines = 1
            )
        }
    }
}

@Composable
private fun LossLineChart(
    points: List<Float>,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier) {
        if (points.size < 2) return@Canvas
        val minVal = (points.minOrNull() ?: 0f)
        val maxVal = (points.maxOrNull() ?: 1.4f)
        val range = (maxVal - minVal).coerceAtLeast(0.05f)
        val stepX = size.width / (points.size - 1).toFloat()

        val path = Path()
        points.forEachIndexed { index, value ->
            val x = index * stepX
            val normalized = ((value - minVal) / range).coerceIn(0f, 1f)
            val plotY = size.height * (1f - normalized)
            if (index == 0) {
                path.moveTo(x, plotY)
            } else {
                path.lineTo(x, plotY)
            }
            if (index == points.lastIndex) {
                drawCircle(
                    color = BallBlue,
                    radius = 4.dp.toPx(),
                    center = Offset(x, plotY)
                )
            }
        }
        drawPath(
            path = path,
            color = BallBlue,
            style = Stroke(width = 2.2.dp.toPx(), cap = StrokeCap.Round)
        )
    }
}
