package com.example

import com.example.data.LadderOutcome
import com.example.data.LadderRecord
import com.example.domain.PredictionEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PredictionEngineTest {

    @Test
    fun emptyHistoryReturnsUniformTwentyFivePercent() {
        val result = PredictionEngine.predict(emptyList())
        assertEquals(0, result.totalRecords)
        assertEquals(4, result.probabilities.size)
        assertEquals(1000, result.probabilities.sumOf { it.percentTenths })
        result.probabilities.forEach {
            assertEquals(250, it.percentTenths)
            assertEquals("25.0%", it.formattedPercent)
        }
    }

    @Test
    fun geometryMappingMatchesGameRuleScreenshots() {
        assertEquals(LadderOutcome.BLUE_3, LadderOutcome.fromGeometry(isBlue = true, isBadgeOnLeft = false))
        assertEquals(LadderOutcome.RED_3, LadderOutcome.fromGeometry(isBlue = false, isBadgeOnLeft = true))
        assertEquals(LadderOutcome.BLUE_4, LadderOutcome.fromGeometry(isBlue = true, isBadgeOnLeft = true))
        assertEquals(LadderOutcome.RED_4, LadderOutcome.fromGeometry(isBlue = false, isBadgeOnLeft = false))
    }

    @Test
    fun chronologicalSortingComputesNextIssueAndTime() {
        val base = listOf(
            record("202612270490", 1_000_000L, LadderOutcome.BLUE_3),
            record("202612270491", 1_060_000L, LadderOutcome.RED_4),
            record("202612270492", 1_120_000L, LadderOutcome.BLUE_3),
            record("202612270493", 1_180_000L, LadderOutcome.RED_3)
        )
        val shuffled = PredictionEngine.predict(base.reversed())
        assertEquals("202612270494", shuffled.nextIssueNo)
        assertNotNull(shuffled.nextDateTimeText)
        assertEquals("202612270493", shuffled.latestRecord?.issueNo)
        assertEquals(1000, shuffled.probabilities.sumOf { it.percentTenths })
    }

    @Test
    fun biasedMemoryRaisesCorrespondingOutcomeAndProducesWalkForwardBacktest() {
        val skewed = (1..200).map { i ->
            val outcome = if (i % 5 != 0) LadderOutcome.BLUE_3 else LadderOutcome.RED_4
            record("20261227${i.toString().padStart(4, '0')}", i * 60_000L, outcome)
        }
        val result = PredictionEngine.predict(skewed)
        assertEquals(200, result.totalRecords)
        assertEquals(1000, result.probabilities.sumOf { it.percentTenths })
        assertEquals(LadderOutcome.BLUE_3, result.topPrediction.outcome)
        assertTrue(result.topPrediction.percentTenths > 400)
        assertNotNull(result.backtestHitRateTenths)
        assertTrue(result.backtestSampleCount > 0)
        assertTrue((result.backtestHitRateTenths ?: 0) > 600)
    }

    private fun record(id: String, timestampMillis: Long, outcome: LadderOutcome): LadderRecord {
        return LadderRecord(
            recordKey = "NO_$id",
            issueNo = id,
            dateTimeText = "2026-12-27 08:00:00",
            timestampMillis = timestampMillis,
            outcomeCode = outcome.code,
            sourceTag = "test"
        )
    }
}
