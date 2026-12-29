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
import androidx.compose.material.icons.rounded.Science
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.R
import com.example.domain.BacktestLabReport
import com.example.ui.theme.BallBlue
import com.example.ui.theme.BallBlueBorder
import com.example.ui.theme.BallBlueSoft
import com.example.ui.theme.BallRed
import com.example.ui.theme.BallRedSoft
import com.example.ui.theme.HairlineBorder
import com.example.ui.theme.InkPrimary
import com.example.ui.theme.InkSecondary
import com.example.ui.theme.InkTertiary
import com.example.ui.theme.PureWhite
import com.example.ui.theme.SoftSurface
import com.example.ui.theme.TrackBackground
import java.util.Locale

@Composable
fun BacktestLabCard(
    report: BacktestLabReport?,
    modifier: Modifier = Modifier
) {
    Surface(
        modifier = modifier
            .fillMaxWidth()
            .testTag("backtest_lab_card"),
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
                            imageVector = Icons.Rounded.Science,
                            contentDescription = null,
                            tint = InkPrimary,
                            modifier = Modifier.size(20.dp)
                        )
                    }
                    Column {
                        Text(
                            text = stringResource(R.string.lab_card_title),
                            fontSize = 15.sp,
                            fontWeight = FontWeight.Bold,
                            color = InkPrimary
                        )
                        Text(
                            text = if (report != null) {
                                stringResource(R.string.lab_card_subtitle_count, report.totalEvaluated)
                            } else {
                                stringResource(R.string.lab_card_subtitle_empty)
                            },
                            fontSize = 11.sp,
                            color = InkSecondary
                        )
                    }
                }

                if (report != null) {
                    val notable = report.isStatisticallyNotable
                    Surface(
                        color = if (notable) BallBlueSoft else SoftSurface,
                        shape = RoundedCornerShape(999.dp)
                    ) {
                        Text(
                            text = if (notable) {
                                stringResource(R.string.lab_badge_notable)
                            } else {
                                stringResource(R.string.lab_badge_random_like)
                            },
                            fontSize = 10.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = if (notable) BallBlue else InkSecondary,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                        )
                    }
                }
            }

            if (report == null) {
                Text(
                    text = stringResource(R.string.lab_empty_hint),
                    style = MaterialTheme.typography.bodySmall,
                    color = InkSecondary
                )
                return@Column
            }

            // 3项核心命中率对比随机基准
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                LabMetricPill(
                    label = stringResource(R.string.lab_metric_exact),
                    value = report.formattedHitRate,
                    hint = "基准25%",
                    highlight = report.hitRateTenths > 250,
                    modifier = Modifier.weight(1f)
                )
                LabMetricPill(
                    label = stringResource(R.string.lab_metric_color),
                    value = report.formattedColorRate,
                    hint = "基准50%",
                    highlight = report.totalEvaluated > 0 && report.colorHits * 2 > report.totalEvaluated,
                    modifier = Modifier.weight(1f)
                )
                LabMetricPill(
                    label = stringResource(R.string.lab_metric_ladder),
                    value = report.formattedLadderRate,
                    hint = "基准50%",
                    highlight = report.totalEvaluated > 0 && report.ladderHits * 2 > report.totalEvaluated,
                    modifier = Modifier.weight(1f)
                )
            }

            // 校准指标：Log-Loss、Brier 分数与 Z-Score
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                LabMetricPill(
                    label = "Log-Loss",
                    value = String.format(Locale.US, "%.3f", report.logLoss),
                    hint = "随机1.386",
                    highlight = report.logLoss < 1.386f,
                    modifier = Modifier.weight(1f)
                )
                LabMetricPill(
                    label = "Brier分数",
                    value = String.format(Locale.US, "%.3f", report.brierScore),
                    hint = "随机0.750",
                    highlight = report.brierScore < 0.750f,
                    modifier = Modifier.weight(1f)
                )
                LabMetricPill(
                    label = "Z-Score",
                    value = String.format(Locale.US, "%+.2f", report.zScore),
                    hint = "≥1.96显著",
                    highlight = report.zScore >= 1.96f,
                    modifier = Modifier.weight(1f)
                )
            }

            // 累计命中率曲线（含 25% 虚线基准）
            if (report.cumulativeRateCurve.size >= 2) {
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(
                            text = stringResource(R.string.lab_curve_title),
                            fontSize = 11.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = InkSecondary
                        )
                        Text(
                            text = stringResource(
                                R.string.lab_streak_summary,
                                report.maxHitStreak,
                                report.maxMissStreak
                            ),
                            fontSize = 10.sp,
                            color = InkTertiary
                        )
                    }
                    HitRateCurveChart(
                        points = report.cumulativeRateCurve,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(74.dp)
                            .clip(RoundedCornerShape(12.dp))
                            .background(SoftSurface)
                            .padding(horizontal = 10.dp, vertical = 8.dp)
                    )
                }
            }

            // 最近 20 期虚拟命中轨迹
            if (report.recentHits.isNotEmpty()) {
                Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
                    Text(
                        text = stringResource(R.string.lab_recent_dots_title, report.recentHits.size),
                        fontSize = 11.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = InkSecondary
                    )
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        report.recentHits.forEach { isHit ->
                            Box(
                                modifier = Modifier
                                    .size(10.dp)
                                    .clip(CircleShape)
                                    .background(if (isHit) BallBlue else TrackBackground)
                            )
                        }
                    }
                }
            }

            // 8 大子模型 + 融合集成排行榜
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(
                    text = stringResource(R.string.lab_leaderboard_title),
                    fontSize = 11.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = InkSecondary
                )
                report.leaderboard.take(6).forEachIndexed { idx, entry ->
                    val isTop = idx == 0
                    Surface(
                        color = if (isTop) BallBlueSoft else SoftSurface,
                        shape = RoundedCornerShape(10.dp),
                        border = if (isTop) BorderStroke(1.dp, BallBlueBorder) else null,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 10.dp, vertical = 6.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                Text(
                                    text = "#${idx + 1}",
                                    fontSize = 11.sp,
                                    fontWeight = FontWeight.Bold,
                                    color = if (isTop) BallBlue else InkTertiary
                                )
                                Text(
                                    text = entry.name,
                                    fontSize = 12.sp,
                                    fontWeight = if (isTop) FontWeight.SemiBold else FontWeight.Normal,
                                    color = InkPrimary
                                )
                            }
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                Text(
                                    text = "LL ${String.format(Locale.US, "%.2f", entry.logLoss)}",
                                    fontSize = 10.sp,
                                    color = InkTertiary
                                )
                                Text(
                                    text = "${entry.formattedHitRate} (${entry.hits}/${entry.total})",
                                    fontSize = 11.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    color = if (entry.hitRateTenths > 250) BallBlue else InkSecondary
                                )
                            }
                        }
                    }
                }
            }

            Text(
                text = stringResource(R.string.lab_honest_note),
                style = MaterialTheme.typography.labelSmall,
                color = InkTertiary
            )
        }
    }
}

@Composable
private fun LabMetricPill(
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
            Text(
                text = label,
                fontSize = 10.sp,
                color = InkSecondary,
                maxLines = 1
            )
            Text(
                text = hint,
                fontSize = 9.sp,
                color = InkTertiary,
                maxLines = 1
            )
        }
    }
}

@Composable
private fun HitRateCurveChart(
    points: List<Float>,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier) {
        if (points.size < 2) return@Canvas
        val minVal = minOf(0.10f, points.minOrNull() ?: 0.15f)
        val maxVal = maxOf(0.45f, points.maxOrNull() ?: 0.40f)
        val range = (maxVal - minVal).coerceAtLeast(0.10f)

        // 25% 随机理论基准虚线
        val baseY = size.height * (1f - ((0.25f - minVal) / range).coerceIn(0f, 1f))
        drawLine(
            color = BallRed.copy(alpha = 0.5f),
            start = Offset(0f, baseY),
            end = Offset(size.width, baseY),
            strokeWidth = 1.2.dp.toPx(),
            pathEffect = PathEffect.dashPathEffect(floatArrayOf(8f, 6f), 0f)
        )

        val stepX = size.width / (points.size - 1).toFloat()
        val path = Path()
        points.forEachIndexed { idx, value ->
            val x = idx * stepX
            val y = size.height * (1f - ((value - minVal) / range).coerceIn(0f, 1f))
            if (idx == 0) path.moveTo(x, y) else path.lineTo(x, y)
            if (idx == points.lastIndex) {
                drawCircle(
                    color = BallBlue,
                    radius = 3.5.dp.toPx(),
                    center = Offset(x, y)
                )
            }
        }
        drawPath(
            path = path,
            color = BallBlue,
            style = Stroke(width = 2.dp.toPx(), cap = StrokeCap.Round)
        )
    }
}
