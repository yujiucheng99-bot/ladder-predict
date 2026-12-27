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
import androidx.compose.ui.text.font.FontWeight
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
 */
@Composable
fun LadderBallBadge(
    outcome: LadderOutcome,
    size: Dp = 56.dp,
    modifier: Modifier = Modifier
) {
    val ballColor = if (outcome.isBlue) BallBlue else BallRed
    val ballSize = size * 0.84f
    val badgeSize = size * 0.36f
    val badgeOffsetX = size * 0.04f
    val badgeOffsetY = size * 0.02f
    val mainFontSize = (size.value * 0.34f).sp
    val badgeFontSize = (size.value * 0.21f).sp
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
                fontSize = mainFontSize,
                fontWeight = FontWeight.Bold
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
                fontSize = badgeFontSize,
                fontWeight = FontWeight.Bold
            )
        }
    }
}
