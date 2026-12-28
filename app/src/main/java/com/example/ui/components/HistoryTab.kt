package com.example.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.History
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.R
import com.example.data.LadderRecord
import com.example.domain.PredictionResult
import com.example.ui.theme.BallBlue
import com.example.ui.theme.BallRed
import com.example.ui.theme.HairlineBorder
import com.example.ui.theme.InkPrimary
import com.example.ui.theme.InkSecondary
import com.example.ui.theme.InkTertiary
import com.example.ui.theme.PureWhite
import com.example.ui.theme.SoftSurface

@Composable
fun HistoryTab(
    recordsNewestFirst: List<LadderRecord>,
    prediction: PredictionResult,
    onDeleteRecord: (String) -> Unit,
    modifier: Modifier = Modifier
) {
    if (recordsNewestFirst.isEmpty()) {
        Box(
            modifier = modifier
                .fillMaxSize()
                .background(PureWhite)
                .padding(horizontal = 24.dp),
            contentAlignment = Alignment.Center
        ) {
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Icon(
                    imageVector = Icons.Outlined.History,
                    contentDescription = null,
                    tint = InkTertiary,
                    modifier = Modifier.size(48.dp)
                )
                Text(
                    text = stringResource(R.string.history_empty_title),
                    style = MaterialTheme.typography.titleMedium,
                    color = InkPrimary
                )
                Text(
                    text = stringResource(R.string.history_empty_hint),
                    style = MaterialTheme.typography.bodySmall,
                    color = InkSecondary,
                    textAlign = TextAlign.Center
                )
            }
        }
        return
    }

    LazyColumn(
        modifier = modifier
            .fillMaxSize()
            .background(PureWhite)
            .testTag("history_list"),
        contentPadding = PaddingValues(top = 6.dp, bottom = 24.dp),
        verticalArrangement = Arrangement.spacedBy(0.dp)
    ) {
        item(key = "summary_header") {
            Surface(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(bottom = 12.dp),
                shape = RoundedCornerShape(20.dp),
                color = SoftSurface,
                border = BorderStroke(1.dp, HairlineBorder)
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 12.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = stringResource(R.string.history_title),
                            style = MaterialTheme.typography.titleMedium,
                            color = InkPrimary
                        )
                        prediction.formattedBacktestRate?.let { rate ->
                            Surface(
                                shape = RoundedCornerShape(999.dp),
                                color = PureWhite,
                                border = BorderStroke(1.dp, HairlineBorder)
                            ) {
                                Text(
                                    text = stringResource(R.string.history_backtest_chip, rate),
                                    style = MaterialTheme.typography.labelSmall,
                                    color = InkPrimary,
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                                )
                            }
                        }
                    }

                    val earliest = prediction.earliestDateTime
                    val latest = prediction.latestDateTime
                    if (earliest != null && latest != null) {
                        Text(
                            text = stringResource(R.string.history_range, earliest, latest),
                            style = MaterialTheme.typography.bodySmall,
                            color = InkSecondary
                        )
                    }
                }
            }
        }

        items(
            items = recordsNewestFirst,
            key = { it.recordKey }
        ) { record ->
            val outcome = record.outcome ?: return@items
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                LadderBallBadge(
                    outcome = outcome,
                    size = 44.dp
                )

                Spacer(modifier = Modifier.size(12.dp))

                Column(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(3.dp)
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Text(
                            text = outcome.label,
                            fontSize = 16.sp,
                            fontWeight = FontWeight.Bold,
                            color = if (outcome.isBlue) BallBlue else BallRed
                        )
                        Text(
                            text = if (record.issueNo.isNotBlank()) {
                                "No.${record.issueNo}"
                            } else {
                                stringResource(R.string.history_no_issue)
                            },
                            fontSize = 13.sp,
                            fontWeight = FontWeight.Medium,
                            color = InkPrimary
                        )
                    }

                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Text(
                            text = record.dateTimeText,
                            style = MaterialTheme.typography.bodySmall,
                            color = InkSecondary
                        )
                        Surface(
                            shape = RoundedCornerShape(6.dp),
                            color = SoftSurface
                        ) {
                            Text(
                                text = record.sourceTag,
                                fontSize = 10.sp,
                                color = InkTertiary,
                                modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp)
                            )
                        }
                    }
                }

                IconButton(
                    onClick = { onDeleteRecord(record.recordKey) },
                    modifier = Modifier.testTag("delete_record_${record.recordKey}")
                ) {
                    Icon(
                        imageVector = Icons.Outlined.Close,
                        contentDescription = stringResource(R.string.cd_delete_record_button),
                        tint = InkTertiary,
                        modifier = Modifier.size(18.dp)
                    )
                }
            }
            HorizontalDivider(thickness = 1.dp, color = HairlineBorder)
        }
    }
}
