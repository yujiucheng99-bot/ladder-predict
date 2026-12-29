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
import androidx.compose.material.icons.rounded.AccountTree
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.R
import com.example.domain.ChannelStat
import com.example.domain.LadderPrototypeReport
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

@Composable
fun LadderPrototypeCard(
    report: LadderPrototypeReport?,
    modifier: Modifier = Modifier
) {
    Surface(
        modifier = modifier
            .fillMaxWidth()
            .testTag("ladder_prototype_card"),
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
                            .size(38.dp)
                            .clip(CircleShape)
                            .background(BallBlueSoft),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.AccountTree,
                            contentDescription = null,
                            tint = BallBlue,
                            modifier = Modifier.size(20.dp)
                        )
                    }
                    Column {
                        Text(
                            text = stringResource(R.string.proto_card_title),
                            fontSize = 15.sp,
                            fontWeight = FontWeight.Bold,
                            color = InkPrimary
                        )
                        Text(
                            text = if (report != null) {
                                stringResource(R.string.proto_card_subtitle, report.sampleCount)
                            } else {
                                stringResource(R.string.proto_need_more)
                            },
                            fontSize = 11.sp,
                            color = InkSecondary
                        )
                    }
                }

                if (report != null) {
                    val notable = report.coupling.isCoupled || report.periodicity.detectedCycle
                    Surface(
                        color = if (notable) BallRedSoft else BallBlueSoft,
                        shape = RoundedCornerShape(999.dp),
                        border = BorderStroke(1.dp, if (notable) BallRedBorder else BallBlueBorder)
                    ) {
                        Text(
                            text = report.verdictTitle,
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Bold,
                            color = if (notable) BallRed else BallBlue,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                        )
                    }
                }
            }

            if (report == null) {
                Text(
                    text = stringResource(R.string.proto_empty_hint),
                    style = MaterialTheme.typography.bodySmall,
                    color = InkSecondary
                )
            } else {
                // 梯子原型双随机源结构简图（起点 × 横线 → 异或单/双）
                LadderTopologyMiniDiagram(
                    leftRatio = report.startChannel.ratioA,
                    rung3Ratio = report.rungChannel.ratioA
                )

                // 双底层通道平衡度与序列特征
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    ChannelHealthBox(
                        title = stringResource(R.string.proto_channel_start),
                        stat = report.startChannel,
                        modifier = Modifier.weight(1f)
                    )
                    ChannelHealthBox(
                        title = stringResource(R.string.proto_channel_rung),
                        stat = report.rungChannel,
                        modifier = Modifier.weight(1f)
                    )
                }

                // 耦合检验 & 短周期伪随机扫描
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    DiagnosticPillBox(
                        label = stringResource(R.string.proto_coupling_label),
                        value = "MI ${String.format(Locale.US, "%.3fb", report.coupling.mutualInfoBits)}",
                        sub = "χ²=${String.format(Locale.US, "%.2f", report.coupling.chiSquareDf1)} · p=${String.format(Locale.US, "%.3f", report.coupling.pValue)}",
                        highlight = report.coupling.isCoupled,
                        modifier = Modifier.weight(1f)
                    )
                    DiagnosticPillBox(
                        label = stringResource(R.string.proto_period_label),
                        value = if (report.periodicity.detectedCycle) {
                            "周期 P=${report.periodicity.bestPeriod}"
                        } else {
                            stringResource(R.string.proto_no_cycle)
                        },
                        sub = "峰匹配 ${String.format(Locale.US, "%.1f%%", report.periodicity.matchRate * 100f)} (Z=${String.format(Locale.US, "%.1f", report.periodicity.zScore)})",
                        highlight = report.periodicity.detectedCycle,
                        modifier = Modifier.weight(1f)
                    )
                }

                // 底层因子重建四项概率
                Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
                    Text(
                        text = stringResource(R.string.proto_factor_dist_title),
                        fontSize = 10.5.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = InkSecondary
                    )
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        report.factorizedProbs.forEach { item ->
                            val isBlue = item.outcome.isBlue
                            Surface(
                                color = if (isBlue) BallBlueSoft else BallRedSoft,
                                shape = RoundedCornerShape(10.dp),
                                border = BorderStroke(1.dp, if (isBlue) BallBlueBorder else BallRedBorder),
                                modifier = Modifier.weight(1f)
                            ) {
                                Column(
                                    modifier = Modifier.padding(vertical = 6.dp),
                                    horizontalAlignment = Alignment.CenterHorizontally
                                ) {
                                    Text(
                                        text = item.outcome.label,
                                        fontSize = 10.sp,
                                        fontWeight = FontWeight.SemiBold,
                                        color = if (isBlue) BallBlue else BallRed
                                    )
                                    Text(
                                        text = item.formattedPercent,
                                        fontSize = 11.5.sp,
                                        fontWeight = FontWeight.Bold,
                                        color = InkPrimary
                                    )
                                }
                            }
                        }
                    }
                }

                Text(
                    text = report.summaryText,
                    style = MaterialTheme.typography.bodySmall,
                    color = InkSecondary
                )
            }

            Text(
                text = stringResource(R.string.proto_honest_note),
                style = MaterialTheme.typography.labelSmall,
                color = InkTertiary
            )
        }
    }
}

@Composable
private fun LadderTopologyMiniDiagram(
    leftRatio: Float,
    rung3Ratio: Float
) {
    Surface(
        color = SoftSurface,
        shape = RoundedCornerShape(12.dp),
        border = BorderStroke(1.dp, HairlineBorder),
        modifier = Modifier.fillMaxWidth()
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Text("左 ${String.format(Locale.US, "%.0f%%", leftRatio * 100f)}", fontSize = 10.sp, fontWeight = FontWeight.Bold, color = InkPrimary)
                Text("右 ${String.format(Locale.US, "%.0f%%", (1f - leftRatio) * 100f)}", fontSize = 10.sp, fontWeight = FontWeight.Bold, color = InkSecondary)
                Text(stringResource(R.string.proto_node_start), fontSize = 9.sp, color = InkTertiary)
            }

            Canvas(
                modifier = Modifier
                    .weight(1f)
                    .height(44.dp)
                    .padding(horizontal = 10.dp)
            ) {
                val topY = 8.dp.toPx()
                val botY = size.height - 8.dp.toPx()
                val leftX = size.width * 0.25f
                val rightX = size.width * 0.75f
                val stroke = 2.dp.toPx()
                drawLine(InkTertiary, Offset(leftX, topY), Offset(leftX, botY), strokeWidth = stroke, cap = StrokeCap.Round)
                drawLine(InkTertiary, Offset(rightX, topY), Offset(rightX, botY), strokeWidth = stroke, cap = StrokeCap.Round)
                val rungs = if (rung3Ratio >= 0.5f) 3 else 4
                for (i in 1..rungs) {
                    val y = topY + (botY - topY) * (i.toFloat() / (rungs + 1))
                    drawLine(BallBlue, Offset(leftX, y), Offset(rightX, y), strokeWidth = 2.2.dp.toPx(), cap = StrokeCap.Round)
                }
                drawCircle(InkPrimary, radius = 3.5.dp.toPx(), center = Offset(leftX, topY))
                drawCircle(InkSecondary, radius = 3.5.dp.toPx(), center = Offset(rightX, topY))
                drawCircle(BallBlue, radius = 3.5.dp.toPx(), center = Offset(leftX, botY))
                drawCircle(BallRed, radius = 3.5.dp.toPx(), center = Offset(rightX, botY))
            }

            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Text("3条 ${String.format(Locale.US, "%.0f%%", rung3Ratio * 100f)}", fontSize = 10.sp, fontWeight = FontWeight.Bold, color = BallBlue)
                Text("4条 ${String.format(Locale.US, "%.0f%%", (1f - rung3Ratio) * 100f)}", fontSize = 10.sp, fontWeight = FontWeight.Bold, color = BallRed)
                Text(stringResource(R.string.proto_node_xor), fontSize = 9.sp, color = InkTertiary)
            }
        }
    }
}

@Composable
private fun ChannelHealthBox(
    title: String,
    stat: ChannelStat,
    modifier: Modifier = Modifier
) {
    Surface(
        modifier = modifier,
        color = SoftSurface,
        shape = RoundedCornerShape(12.dp),
        border = BorderStroke(1.dp, HairlineBorder)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 10.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            Text(text = title, fontSize = 10.5.sp, fontWeight = FontWeight.SemiBold, color = InkSecondary)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text(
                    text = "${stat.labelA} ${String.format(Locale.US, "%.1f%%", stat.ratioA * 100f)}",
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Bold,
                    color = BallBlue
                )
                Text(
                    text = "${stat.labelB} ${String.format(Locale.US, "%.1f%%", (1f - stat.ratioA) * 100f)}",
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Bold,
                    color = BallRed
                )
            }
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(6.dp)
                    .clip(CircleShape)
                    .background(BallRedSoft)
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth(stat.ratioA.coerceIn(0.05f, 0.95f))
                        .height(6.dp)
                        .clip(CircleShape)
                        .background(BallBlue)
                )
            }
            Spacer(modifier = Modifier.height(1.dp))
            Text(
                text = "游程Z ${String.format(Locale.US, "%+.2f", stat.runsZ)} · r1 ${String.format(Locale.US, "%+.2f", stat.lag1Corr)}",
                fontSize = 9.5.sp,
                color = InkTertiary,
                maxLines = 1
            )
        }
    }
}

@Composable
private fun DiagnosticPillBox(
    label: String,
    value: String,
    sub: String,
    highlight: Boolean,
    modifier: Modifier = Modifier
) {
    Surface(
        modifier = modifier,
        color = if (highlight) BallRedSoft else TrackBackground,
        shape = RoundedCornerShape(10.dp),
        border = BorderStroke(1.dp, if (highlight) BallRedBorder else HairlineBorder)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 10.dp, vertical = 7.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp)
        ) {
            Text(text = label, fontSize = 9.5.sp, color = InkSecondary)
            Text(
                text = value,
                fontSize = 11.5.sp,
                fontWeight = FontWeight.Bold,
                color = if (highlight) BallRed else InkPrimary,
                maxLines = 1
            )
            Text(text = sub, fontSize = 9.sp, color = InkTertiary, maxLines = 1)
        }
    }
}
