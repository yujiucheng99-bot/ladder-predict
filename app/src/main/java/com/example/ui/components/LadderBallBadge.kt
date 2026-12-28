package com.example.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.PlatformTextStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.R
import com.example.data.LadderOutcome
import com.example.ui.theme.BadgeBlack
import com.example.ui.theme.BallBlue
import com.example.ui.theme.BallRed
import com.example.ui.theme.PureWhite

/**
 * 严格还原梯子游戏开奖图形标记：
 * - 蓝球(单) / 红球(双)
 * - 黑色角标(3或4)位于左上角(红三/蓝四)或右上角(蓝三/红四)
 * 使用 includeFontPadding = false 确保数字 3/4 与中文 单/双 在圆心绝对居中不偏移。
 */
@Composable
fun LadderBallBadge(
    outcome: LadderOutcome,
    size: Dp = 56.dp,
    modifier: Modifier = Modifier
) {
    val ballColor = if (outcome.isBlue) BallBlue else BallRed
    val ballSize = size * 0.80f
    val badgeSize = size * 0.40f
    val badgeOffsetX = size * 0.01f
    val badgeOffsetY = size * 0.01f
    val mainFontSize = (size.value * 0.34f).sp
    val badgeFontSize = (size.value * 0.22f).sp
    val description = stringResource(R.string.cd_ball_badge, outcome.label)

    Box(
        modifier = modifier
            .size(size)
            .semantics { contentDescription = description },
        contentAlignment = Alignment.Center
    ) {
        Box(
            modifier = Modifier
                .size(ballSize)
                .clip(CircleShape)
                .background(ballColor),
            contentAlignment = Alignment.Center
        ) {
            Text(
                text = outcome.centerChar,
                color = PureWhite,
                style = TextStyle(
                    fontSize = mainFontSize,
                    lineHeight = mainFontSize,
                    fontWeight = FontWeight.Bold,
                    textAlign = TextAlign.Center,
                    platformStyle = PlatformTextStyle(includeFontPadding = false)
                )
            )
        }

        Box(
            modifier = Modifier
                .align(if (outcome.isBadgeOnLeft) Alignment.TopStart else Alignment.TopEnd)
                .offset(
                    x = if (outcome.isBadgeOnLeft) badgeOffsetX else -badgeOffsetX,
                    y = badgeOffsetY
                )
                .size(badgeSize)
                .clip(CircleShape)
                .background(BadgeBlack)
                .border(width = 1.5.dp, color = PureWhite, shape = CircleShape),
            contentAlignment = Alignment.Center
        ) {
            Text(
                text = outcome.ladderCount.toString(),
                color = PureWhite,
                style = TextStyle(
                    fontSize = badgeFontSize,
                    lineHeight = badgeFontSize,
                    fontWeight = FontWeight.Bold,
                    textAlign = TextAlign.Center,
                    platformStyle = PlatformTextStyle(includeFontPadding = false)
                )
            )
        }
    }
}
