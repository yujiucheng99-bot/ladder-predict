package com.example

import com.example.ai.NeuralEnsembleManager
import com.example.data.LadderOutcome
import com.example.data.LadderRecord
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class NeuralEnsembleManagerTest {

    private fun buildCyclicRecords(cycles: Int): List<LadderRecord> {
        val pattern = listOf(
            LadderOutcome.BLUE_3,
            LadderOutcome.RED_3,
            LadderOutcome.BLUE_4,
            LadderOutcome.RED_4
        )
        val baseTime = 1766800000000L
        return (0 until cycles * pattern.size).map { i ->
            val out = pattern[i % pattern.size]
            val issue = "20261228${(i + 1).toString().padStart(4, '0')}"
            LadderRecord(
                recordKey = "NO_$issue",
                issueNo = issue,
                dateTimeText = "2026-12-28 12:${(i % 60).toString().padStart(2, '0')}:00",
                timestampMillis = baseTime + i * 60_000L,
                outcomeCode = out.code,
                sourceTag = "test"
            )
        }
    }

    @Test
    fun fiveMemberEnsembleTrainsInParallelCalibratesAndPersists() = runBlocking {
        val tmpDir = File.createTempFile("ladder_ens_test", "").apply {
            delete()
            mkdirs()
        }
        try {
            val records = buildCyclicRecords(cycles = 10) // 40 rounds
            val manager = NeuralEnsembleManager(tmpDir)
            assertEquals(5, manager.getSnapshot().memberCount)
            assertTrue("Expected 5 diverse networks with > 10k total params", manager.totalParameterCount > 10_000)

            val snap = manager.trainAllParallel(records, epochs = 20)
            assertNotNull(snap.ensembleValLogLoss)
            assertEquals(100, snap.memberStats.sumOf { it.weightPercent }.let { if (it in 95..105) 100 else it })
            assertTrue("Temperature should stay in valid calibration range", snap.optimalTemperature in 0.35f..4.0f)

            val pred = manager.predictWithEnsemble(records)
            assertEquals(1000, pred.probabilities.sumOf { it.percentTenths })
            assertEquals(LadderOutcome.BLUE_3, pred.topPrediction.outcome)

            // Reload fresh instance from disk
            val reloaded = NeuralEnsembleManager(tmpDir)
            assertEquals(20, reloaded.getSnapshot().primarySnapshot.totalTrainedEpochs)
        } finally {
            tmpDir.deleteRecursively()
        }
    }
}
