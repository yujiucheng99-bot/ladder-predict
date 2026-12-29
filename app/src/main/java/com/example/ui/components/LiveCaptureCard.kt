package com.example.ui.components

import androidx.compose.foundation.BorderStroke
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
import androidx.compose.material.icons.rounded.Cast
import androidx.compose.material.icons.rounded.Layers
import androidx.compose.material.icons.rounded.StopCircle
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.R
import com.example.capture.LiveCaptureState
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

@Composable
fun LiveCaptureCard(
    captureState: LiveCaptureState,
    hasOverlayPermission: Boolean,
    onRequestOverlayPermission: () -> Unit,
    onReshowOverlay: () -> Unit,
    onStartClick: () -> Unit,
    onStopClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val active = captureState.isCapturing
    val warn = captureState.isBlackFrameWarning

    Surface(
        modifier = modifier
            .fillMaxWidth()
            .testTag("live_capture_card"),
        shape = RoundedCornerShape(22.dp),
        color = PureWhite,
        border = BorderStroke(
            width = if (active) 1.5.dp else 1.dp,
            color = when {
                warn -> BallRedBorder
                active -> BallBlueBorder
                else -> HairlineBorder
            }
        )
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
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier.weight(1f)
                ) {
                    Box(
                        modifier = Modifier
                            .size(36.dp)
                            .clip(CircleShape)
                            .background(if (active) BallBlueSoft else SoftSurface),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Cast,
                            contentDescription = null,
                            tint = if (active) BallBlue else InkPrimary,
                            modifier = Modifier.size(20.dp)
                        )
                    }
                    Column {
                        Text(
                            text = stringResource(R.string.live_capture_title),
                            fontSize = 15.sp,
                            fontWeight = FontWeight.Bold,
                            color = InkPrimary
                        )
                        Text(
                            text = stringResource(R.string.live_capture_subtitle),
                            fontSize = 11.sp,
                            color = InkSecondary
                        )
                    }
                }

                Surface(
                    color = when {
                        warn -> BallRedSoft
                        active -> BallBlueSoft
                        else -> SoftSurface
                    },
                    shape = RoundedCornerShape(999.dp)
                ) {
                    Text(
                        text = when {
                            warn -> "防截屏"
                            active -> "读取中"
                            else -> "未开启"
                        },
                        fontSize = 11.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = when {
                            warn -> BallRed
                            active -> BallBlue
                            else -> InkSecondary
                        },
                        modifier = Modifier.padding(horizontal = 9.dp, vertical = 3.dp)
                    )
                }
            }

            Surface(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(12.dp),
                color = if (warn) BallRedSoft else SoftSurface
            ) {
                Column(
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
                    verticalArrangement = Arrangement.spacedBy(3.dp)
                ) {
                    Text(
                        text = captureState.statusText,
                        fontSize = 12.sp,
                        color = if (warn) BallRed else InkPrimary
                    )
                    if (captureState.sessionAddedCount > 0 || captureState.pendingFrameCount > 0 || captureState.processedFrameCount > 0) {
                        val latestDesc = buildString {
                            if (captureState.sessionAddedCount > 0) {
                                append("本次新增 ${captureState.sessionAddedCount} 期")
                                captureState.lastCapturedIssue?.let { append(" · 最新 No.$it") }
                                captureState.lastCapturedOutcome?.let { append("（$it）") }
                            } else {
                                append("高速队列已扫 ${captureState.processedFrameCount} 帧")
                            }
                            if (captureState.pendingFrameCount > 0) {
                                append(" · 待解析 ${captureState.pendingFrameCount} 帧")
                            }
                        }
                        Text(
                            text = latestDesc,
                            fontSize = 11.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = BallBlue
                        )
                    }
                }
            }

            Button(
                onClick = if (active) onStopClick else onStartClick,
                shape = RoundedCornerShape(14.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = if (active) BallRed else InkPrimary,
                    contentColor = PureWhite
                ),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(48.dp)
                    .testTag(if (active) "stop_live_capture_button" else "start_live_capture_button")
            ) {
                Icon(
                    imageVector = if (active) Icons.Rounded.StopCircle else Icons.Rounded.Cast,
                    contentDescription = null,
                    modifier = Modifier.size(18.dp)
                )
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    text = if (active) {
                        stringResource(R.string.live_capture_stop)
                    } else {
                        stringResource(R.string.live_capture_start)
                    },
                    fontSize = 14.sp,
                    fontWeight = FontWeight.SemiBold
                )
            }

            Surface(
                modifier = Modifier
                    .fillMaxWidth()
                    .testTag("overlay_permission_row"),
                shape = RoundedCornerShape(14.dp),
                color = if (hasOverlayPermission) BallBlueSoft else SoftSurface,
                border = BorderStroke(1.dp, if (hasOverlayPermission) BallBlueBorder else HairlineBorder)
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 12.dp, vertical = 10.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            modifier = Modifier.weight(1f)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Layers,
                                contentDescription = null,
                                tint = if (hasOverlayPermission) BallBlue else InkSecondary,
                                modifier = Modifier.size(18.dp)
                            )
                            Column {
                                Text(
                                    text = stringResource(R.string.live_overlay_title),
                                    fontSize = 13.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    color = InkPrimary
                                )
                                Text(
                                    text = if (hasOverlayPermission) {
                                        stringResource(R.string.live_overlay_granted)
                                    } else {
                                        stringResource(R.string.live_overlay_not_granted)
                                    },
                                    fontSize = 11.sp,
                                    color = if (hasOverlayPermission) BallBlue else InkSecondary
                                )
                            }
                        }

                        if (!hasOverlayPermission) {
                            OutlinedButton(
                                onClick = onRequestOverlayPermission,
                                shape = RoundedCornerShape(10.dp),
                                border = BorderStroke(1.dp, BallBlueBorder),
                                modifier = Modifier
                                    .height(48.dp)
                                    .testTag("grant_overlay_button")
                            ) {
                                Text(
                                    text = stringResource(R.string.live_overlay_grant_button),
                                    fontSize = 12.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    color = BallBlue
                                )
                            }
                        } else if (active) {
                            TextButton(
                                onClick = onReshowOverlay,
                                modifier = Modifier
                                    .height(48.dp)
                                    .testTag("reshow_overlay_button")
                            ) {
                                Text(
                                    text = stringResource(R.string.live_overlay_reshow_button),
                                    fontSize = 12.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    color = BallBlue
                                )
                            }
                        }
                    }

                    Text(
                        text = stringResource(R.string.live_overlay_note),
                        fontSize = 10.5.sp,
                        color = InkTertiary
                    )
                }
            }

            Text(
                text = stringResource(R.string.live_capture_note),
                style = MaterialTheme.typography.labelSmall,
                color = InkTertiary
            )
        }
    }
}
