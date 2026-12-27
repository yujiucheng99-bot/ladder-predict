package com.example

import com.example.data.LadderOutcome
import com.example.data.LadderRecord
import com.example.domain.PredictionEngine
import org.junit.Assert.assertEquals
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
    fun chronologicalSortingIsOrderIndependent() {
        val base = listOf(
            record("1", 1000L, LadderOutcome.BLUE_3),
            record("2", 2000L, LadderOutcome.RED_4),
            record("3", 3000L, LadderOutcome.BLUE_3),
            record("4", 4000L, LadderOutcome.RED_3),
            record("5", 5000L, LadderOutcome.BLUE_3),
            record("6", 6000L, LadderOutcome.RED_4),
            record("7", 7000L, LadderOutcome.BLUE_3)
        )
        val forward = PredictionEngine.predict(base)
        val shuffled = PredictionEngine.predict(base.reversed())

        assertEquals(
            forward.probabilities.map { it.percentTenths },
            shuffled.probabilities.map { it.percentTenths }
        )
        assertEquals(forward.topPrediction.outcome, shuffled.topPrediction.outcome)
        assertEquals(1000, forward.probabilities.sumOf { it.percentTenths })
    }

    @Test
    fun biasedMemoryRaisesCorrespondingOutcomeProbabilityAndSumsToHundred() {
        val skewed = (1..200).map { i ->
            val outcome = if (i % 5 != 0) LadderOutcome.BLUE_3 else LadderOutcome.RED_4
            record(i.toString(), i * 60_000L, outcome)
        }
        val result = PredictionEngine.predict(skewed)
        assertEquals(200, result.totalRecords)
        assertEquals(1000, result.probabilities.sumOf { it.percentTenths })
        assertEquals(LadderOutcome.BLUE_3, result.topPrediction.outcome)
        assertTrue(result.topPrediction.percentTenths > 400)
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
