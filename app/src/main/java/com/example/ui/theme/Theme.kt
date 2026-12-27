package com.example.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

private val PureWhiteColorScheme = lightColorScheme(
    primary = InkPrimary,
    onPrimary = PureWhite,
    primaryContainer = SoftSurface,
    onPrimaryContainer = InkPrimary,
    secondary = BallBlue,
    onSecondary = PureWhite,
    secondaryContainer = BallBlueSoft,
    onSecondaryContainer = BallBlue,
    tertiary = BallRed,
    onTertiary = PureWhite,
    tertiaryContainer = BallRedSoft,
    onTertiaryContainer = BallRed,
    background = PureWhite,
    onBackground = InkPrimary,
    surface = PureWhite,
    onSurface = InkPrimary,
    surfaceVariant = SoftSurface,
    onSurfaceVariant = InkSecondary,
    outline = HairlineBorder,
    outlineVariant = TrackBackground
)

private val LadderTypography = Typography(
    headlineLarge = TextStyle(
        fontSize = 36.sp,
        lineHeight = 42.sp,
        fontWeight = FontWeight.Bold,
        letterSpacing = (-0.5).sp,
        color = InkPrimary
    ),
    headlineMedium = TextStyle(
        fontSize = 26.sp,
        lineHeight = 32.sp,
        fontWeight = FontWeight.Bold,
        color = InkPrimary
    ),
    titleLarge = TextStyle(
        fontSize = 20.sp,
        lineHeight = 26.sp,
        fontWeight = FontWeight.SemiBold,
        color = InkPrimary
    ),
    titleMedium = TextStyle(
        fontSize = 16.sp,
        lineHeight = 22.sp,
        fontWeight = FontWeight.SemiBold,
        color = InkPrimary
    ),
    bodyMedium = TextStyle(
        fontSize = 14.sp,
        lineHeight = 20.sp,
        fontWeight = FontWeight.Normal,
        color = InkSecondary
    ),
    bodySmall = TextStyle(
        fontSize = 12.sp,
        lineHeight = 17.sp,
        fontWeight = FontWeight.Normal,
        color = InkSecondary
    ),
    labelLarge = TextStyle(
        fontSize = 15.sp,
        lineHeight = 20.sp,
        fontWeight = FontWeight.SemiBold,
        color = PureWhite
    ),
    labelSmall = TextStyle(
        fontSize = 11.sp,
        lineHeight = 14.sp,
        fontWeight = FontWeight.Medium,
        color = InkTertiary
    )
)

@Composable
fun LadderPredictTheme(
    content: @Composable () -> Unit
) {
    // 严格遵循用户纯白色界面需求，始终采用纯白浅色主题
    MaterialTheme(
        colorScheme = PureWhiteColorScheme,
        typography = LadderTypography,
        content = content
    )
}
