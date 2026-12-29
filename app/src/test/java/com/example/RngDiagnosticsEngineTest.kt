package com.example

import com.example.data.LadderOutcome
import com.example.data.LadderRecord
import com.example.domain.RandomnessVerdict
import com.example.domain.RngDiagnosticsEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class RngDiagnosticsEngineTest {

    private fun makeRecords(outcomes: List<LadderOutcome>): List<LadderRecord> {
        val base = 1766800000000L
        return outcomes.mapIndexed { idx, out ->
            val issue = "20261228${(idx + 1).toString().padStart(4, '0')}"
            LadderRecord(
                recordKey = "NO_$issue",
                issueNo = issue,
                dateTimeText = "2026-12-28 12:${(idx % 60).toString().padStart(2, '0')}:00",
                timestampMillis = base + idx * 60_000L,
                outcomeCode = out.code,
                sourceTag = "test"
            )
        }
    }

    @Test
    fun returnsNullWhenTooFewRecords() {
        val few = makeRecords(List(12) { LadderOutcome.BLUE_3 })
        assertNull(RngDiagnosticsEngine.analyze(few))
    }

    @Test
    fun detectsStrongBiasAndLowConditionalEntropyOnSkewedCyclicData() {
        val cyclic = List(80) { i ->
            when (i % 4) {
                0 -> LadderOutcome.BLUE_3
                1 -> LadderOutcome.BLUE_3
                2 -> LadderOutcome.BLUE_3
                else -> LadderOutcome.RED_4
            }
        }
        val report = RngDiagnosticsEngine.analyze(makeRecords(cyclic))
        assertNotNull(report)
        report!!
        assertEquals(80, report.sampleCount)
        assertEquals(RandomnessVerdict.SIGNIFICANT_BIAS, report.verdict)
        assertTrue("Chi-square p-value should be very small", report.chiSquarePValue < 0.01f)
        assertTrue("Conditional entropy should be well below 2.0", report.conditionalEntropyBits < 1.5f)
        assertTrue("Should compute lag correlations", report.lagCorrelations.isNotEmpty())
    }

    @Test
    fun balancedUniformCycleHasNearZeroChiSquare() {
        val balanced = List(100) { i -> LadderOutcome.entries[i % 4] }
        val report = RngDiagnosticsEngine.analyze(makeRecords(balanced))
        assertNotNull(report)
        report!!
        assertTrue("Balanced distribution should have chi-square ~ 0", report.chiSquare < 0.01f)
        assertEquals(1.0f, report.chiSquarePValue, 0.01f)
        assertEquals(2.0f, report.shannonEntropyBits, 0.01f)
    }
}
