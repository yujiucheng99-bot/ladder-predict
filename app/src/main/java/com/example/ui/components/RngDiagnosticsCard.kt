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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Analytics
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.R
import com.example.domain.LagCorrelation
import com.example.domain.RandomnessVerdict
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
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max

@Composable
fun RngDiagnosticsCard(
    report: RngDiagnosticsReport?,
    modifier: Modifier = Modifier
) {
    Surface(
        modifier = modifier
            .fillMaxWidth()
            .testTag("rng_diagnostics_card"),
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
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier.weight(1f)
                ) {
                    Box(
                        modifier = Modifier
                            .size(36.dp)
                            .clip(CircleShape)
                            .background(SoftSurface),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Analytics,
                            contentDescription = null,
                            tint = InkPrimary,
                            modifier = Modifier.size(20.dp)
                        )
                    }
                    Column {
                        Text(
                            text = stringResource(R.string.rng_diag_title),
                            fontSize = 15.sp,
                            fontWeight = FontWeight.Bold,
                            color = InkPrimary
                        )
                        Text(
                            text = if (report != null) {
                                stringResource(R.string.rng_diag_subtitle, report.sampleCount)
                            } else {
                                stringResource(R.string.rng_diag_need_more)
                            },
                            fontSize = 11.sp,
                            color = InkSecondary
                        )
                    }
                }

                if (report != null) {
                    val isNotable = report.verdict == RandomnessVerdict.SIGNIFICANT_BIAS
                    val isMild = report.verdict == RandomnessVerdict.MILD_DEVIATION
                    Surface(
                        color = when {
                            isNotable -> BallBlueSoft
                            isMild -> BallRedSoft
                            else -> SoftSurface
                        },
                        shape = RoundedCornerShape(999.dp),
                        border = BorderStroke(
                            1.dp,
                            when {
                                isNotable -> BallBlueBorder
                                isMild -> BallRedBorder
                                else -> HairlineBorder
                            }
                        )
                    ) {
                        Text(
                            text = report.verdict.label,
                            fontSize = 10.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = when {
                                isNotable -> BallBlue
                                isMild -> BallRed
                                else -> InkSecondary
                            },
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                        )
                    }
                }
            }

            if (report == null) {
                Text(
                    text = stringResource(R.string.rng_diag_empty_hint),
                    style = MaterialTheme.typography.bodySmall,
                    color = InkSecondary
                )
                return@Column
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                DiagMetricTile(
                    label = "卡方 p 值",
                    value = String.format(Locale.US, "%.3f", report.chiSquarePValue),
                    hint = "χ²=${String.format(Locale.US, "%.1f", report.chiSquare)}",
                    highlight = report.chiSquarePValue < 0.05f,
                    modifier = Modifier.weight(1f)
                )
                DiagMetricTile(
                    label = "单/双游程",
                    value = String.format(Locale.US, "%+.2f", report.colorRunsZ),
                    hint = "|Z|≥1.96异常",
                    highlight = abs(report.colorRunsZ) >= 1.96f,
                    modifier = Modifier.weight(1f)
                )
                DiagMetricTile(
                    label = "条件熵",
                    value = String.format(Locale.US, "%.3f", report.conditionalEntropyBits),
                    hint = "随机2.000",
                    highlight = report.conditionalEntropyBits < 1.92f,
                    modifier = Modifier.weight(1f)
                )
            }

            // 四项实际占比 vs 25% 基准
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(
                    text = stringResource(R.string.rng_diag_dist_title),
                    fontSize = 11.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = InkSecondary
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    report.outcomeStats.forEach { stat ->
                        val pct = stat.ratio * 100f
                        val accent = if (stat.outcome.isBlue) BallBlue else BallRed
                        Column(
                            modifier = Modifier.weight(1f),
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            Text(
                                text = String.format(Locale.US, "%.1f%%", pct),
                                fontSize = 11.5.sp,
                                fontWeight = FontWeight.Bold,
                                color = accent
                            )
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(6.dp)
                                    .clip(CircleShape)
                                    .background(TrackBackground)
                            ) {
                                Box(
                                    modifier = Modifier
                                        .fillMaxWidth((stat.ratio / 0.5f).coerceIn(0f, 1f))
                                        .height(6.dp)
                                        .clip(CircleShape)
                                        .background(accent)
                                )
                            }
                            Text(
                                text = "${stat.outcome.label} (${stat.count})",
                                fontSize = 9.5.sp,
                                color = InkTertiary,
                                maxLines = 1
                            )
                        }
                    }
                }
            }

            // 1~10 阶自相关系数图
            if (report.lagCorrelations.isNotEmpty()) {
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text(
                        text = stringResource(
                            R.string.rng_diag_autocorr_title,
                            String.format(Locale.US, "%.2f", report.significanceThreshold)
                        ),
                        fontSize = 11.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = InkSecondary
                    )
                    AutocorrelationChart(
                        lags = report.lagCorrelations,
                        threshold = report.significanceThreshold,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(78.dp)
                            .clip(RoundedCornerShape(12.dp))
                            .background(SoftSurface)
                            .padding(horizontal = 10.dp, vertical = 8.dp)
                    )
                }
            }

            Text(
                text = report.summaryText,
                style = MaterialTheme.typography.bodySmall,
                color = InkSecondary
            )
        }
    }
}

@Composable
private fun DiagMetricTile(
    label: String,
    value: String,
    hint: String,
    highlight: Boolean,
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
                .padding(horizontal = 6.dp, vertical = 7.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Text(
                text = value,
                fontSize = 13.5.sp,
                fontWeight = FontWeight.Bold,
                color = if (highlight) BallBlue else InkPrimary,
                maxLines = 1
            )
            Spacer(modifier = Modifier.height(1.dp))
            Text(text = label, fontSize = 10.sp, color = InkSecondary, maxLines = 1)
            Text(text = hint, fontSize = 9.sp, color = InkTertiary, maxLines = 1)
        }
    }
}

@Composable
private fun AutocorrelationChart(
    lags: List<LagCorrelation>,
    threshold: Float,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier) {
        if (lags.isEmpty()) return@Canvas
        val maxAbs = maxOf(
            threshold * 1.4f,
            lags.maxOfOrNull { max(abs(it.colorCorr), abs(it.ladderCorr)) } ?: 0.1f,
            0.08f
        )
        val centerY = size.height * 0.5f
        val halfH = size.height * 0.45f

        // 0 轴
        drawLine(
            color = HairlineBorder,
            start = Offset(0f, centerY),
            end = Offset(size.width, centerY),
            strokeWidth = 1.dp.toPx()
        )
        // ±95% 显著性虚线
        val threshOffset = (threshold / maxAbs).coerceIn(0f, 1f) * halfH
        val dash = PathEffect.dashPathEffect(floatArrayOf(6f, 5f), 0f)
        drawLine(
            color = BallRed.copy(alpha = 0.45f),
            start = Offset(0f, centerY - threshOffset),
            end = Offset(size.width, centerY - threshOffset),
            strokeWidth = 1.dp.toPx(),
            pathEffect = dash
        )
        drawLine(
            color = BallRed.copy(alpha = 0.45f),
            start = Offset(0f, centerY + threshOffset),
            end = Offset(size.width, centerY + threshOffset),
            strokeWidth = 1.dp.toPx(),
            pathEffect = dash
        )

        val groupW = size.width / lags.size.toFloat()
        val barW = (groupW * 0.28f).coerceAtLeast(3.dp.toPx())
        lags.forEachIndexed { idx, lag ->
            val groupCenter = groupW * (idx + 0.5f)
            // 单/双 蓝条
            val ch = (lag.colorCorr / maxAbs).coerceIn(-1f, 1f) * halfH
            drawRect(
                color = BallBlue.copy(alpha = if (abs(lag.colorCorr) >= threshold) 1f else 0.65f),
                topLeft = Offset(groupCenter - barW - 1.dp.toPx(), if (ch >= 0f) centerY - ch else centerY),
                size = Size(barW, max(2f, abs(ch)))
            )
            // 3/4 红条
            val lh = (lag.ladderCorr / maxAbs).coerceIn(-1f, 1f) * halfH
            drawRect(
                color = BallRed.copy(alpha = if (abs(lag.ladderCorr) >= threshold) 1f else 0.65f),
                topLeft = Offset(groupCenter + 1.dp.toPx(), if (lh >= 0f) centerY - lh else centerY),
                size = Size(barW, max(2f, abs(lh)))
            )
        }
    }
}
