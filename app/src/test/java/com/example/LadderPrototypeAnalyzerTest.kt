package com.example

import com.example.data.LadderOutcome
import com.example.data.LadderRecord
import com.example.domain.LadderPrototypeAnalyzer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class LadderPrototypeAnalyzerTest {

    private fun makeRecords(outcomes: List<LadderOutcome>): List<LadderRecord> {
        val base = 1766800000000L
        return outcomes.mapIndexed { i, out ->
            val issue = "20261229${(i + 1).toString().padStart(4, '0')}"
            LadderRecord(
                recordKey = "NO_$issue",
                issueNo = issue,
                dateTimeText = "2026-12-29 12:${(i % 60).toString().padStart(2, '0')}:00",
                timestampMillis = base + i * 60_000L,
                outcomeCode = out.code,
                sourceTag = "test"
            )
        }
    }

    @Test
    fun detectsStrongStartRungCouplingAndNormalizedProbs() {
        // Every LEFT start has 3 rungs (RED_3) and every RIGHT start has 4 rungs (RED_4) -> perfectly coupled!
        val seq = List(40) { if (it % 2 == 0) LadderOutcome.RED_3 else LadderOutcome.RED_4 }
        val report = LadderPrototypeAnalyzer.analyze(makeRecords(seq))
        assertNotNull(report)
        report!!
        assertTrue("Expected coupling detected (p=${report.coupling.pValue})", report.coupling.isCoupled)
        assertTrue("Expected high mutual info, got ${report.coupling.mutualInfoBits}", report.coupling.mutualInfoBits > 0.8f)
        assertEquals(1000, report.factorizedProbs.sumOf { it.percentTenths })
    }

    @Test
    fun detectsExactShortCyclePeriodicity() {
        val cycle = listOf(LadderOutcome.BLUE_3, LadderOutcome.RED_3, LadderOutcome.BLUE_4, LadderOutcome.RED_4)
        val seq = List(48) { cycle[it % 4] }
        val report = LadderPrototypeAnalyzer.analyze(makeRecords(seq))
        assertNotNull(report)
        report!!
        assertTrue("Expected cycle P=4 detected", report.periodicity.detectedCycle)
        assertEquals(4, report.periodicity.bestPeriod)
        assertEquals(1.0f, report.periodicity.matchRate, 0.001f)
    }

    @Test
    fun xorTopologyHoldsForAllOutcomes() {
        // Rule check: startLeft XOR isThreeRungs == isBlue (蓝单)
        LadderOutcome.entries.forEach { out ->
            val startLeft = out.isBadgeOnLeft
            val isThree = out.ladderCount == 3
            assertEquals("XOR failed for $out", out.isBlue, startLeft != isThree)
        }
    }
}
