package com.example

import com.example.ai.LadderNeuralBrain
import com.example.data.LadderOutcome
import com.example.data.LadderRecord
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class LadderNeuralBrainTest {

    private fun buildCyclicRecords(cycles: Int): List<LadderRecord> {
        val pattern = listOf(
            LadderOutcome.BLUE_3,
            LadderOutcome.RED_3,
            LadderOutcome.BLUE_4,
            LadderOutcome.RED_4
        )
        val baseTime = 1766800000000L
        val list = mutableListOf<LadderRecord>()
        for (i in 0 until cycles * pattern.size) {
            val out = pattern[i % pattern.size]
            val issue = "20261228${(i + 1).toString().padStart(4, '0')}"
            list.add(
                LadderRecord(
                    recordKey = "NO_$issue",
                    issueNo = issue,
                    dateTimeText = "2026-12-28 12:${(i % 60).toString().padStart(2, '0')}:00",
                    timestampMillis = baseTime + i * 60_000L,
                    outcomeCode = out.code,
                    sourceTag = "测试",
                    createdAtMillis = baseTime + i * 60_000L
                )
            )
        }
        return list
    }

    @Test
    fun brainLearnsRepeatingPatternAndDecreasesLoss() {
        val records = buildCyclicRecords(cycles = 12) // 48 rounds
        val brain = LadderNeuralBrain(storageFile = null, seed = 42L)

        val result = brain.train(records, epochs = 40, baseLearningRate = 0.02)
        val snap = result.snapshot

        assertTrue("Expected at least 2 loss points", snap.lossHistory.size >= 2)
        val firstLoss = snap.lossHistory.first()
        val lastLoss = snap.lossHistory.last()
        assertTrue("Loss should decrease after BPTT training: $firstLoss -> $lastLoss", lastLoss < firstLoss)
        assertTrue("Validation accuracy should beat 25% baseline on cyclic sequence, got ${snap.validationAccuracyTenths}",
            (snap.validationAccuracyTenths ?: 0) >= 600)
        assertEquals(40, snap.totalTrainedEpochs)
        assertEquals(48, snap.trainedRecordCount)

        // Predict next after RED_4 should strongly favor BLUE_3
        val pred = brain.predictWithBrain(records)
        assertEquals(1000, pred.probabilities.sumOf { it.percentTenths })
        assertEquals(LadderOutcome.BLUE_3, pred.topPrediction.outcome)
    }

    @Test
    fun brainPersistsWeightsAndTracksOnlineEvaluation() {
        val tmpFile = File.createTempFile("ladder_brain_test", ".json")
        try {
            val records = buildCyclicRecords(cycles = 6) // 24 rounds
            val brain1 = LadderNeuralBrain(storageFile = tmpFile, seed = 123L)
            brain1.train(records, epochs = 15)
            val predBefore = brain1.predictWithBrain(records)
            assertNotNull(predBefore.topPrediction)

            // Reload from disk into a fresh instance
            val brain2 = LadderNeuralBrain(storageFile = tmpFile, seed = 999L)
            val snap2 = brain2.getSnapshot()
            assertEquals(15, snap2.totalTrainedEpochs)
            assertEquals(24, snap2.trainedRecordCount)
            assertTrue(snap2.level >= 2)

            // Simulate next round matching the brain's saved prediction
            val nextRecord = LadderRecord(
                recordKey = "NO_${predBefore.nextIssueNo}",
                issueNo = predBefore.nextIssueNo ?: "202612280025",
                dateTimeText = predBefore.nextDateTimeText ?: "2026-12-28 12:25:00",
                timestampMillis = records.last().timestampMillis + 60_000L,
                outcomeCode = predBefore.topPrediction.outcome.code,
                sourceTag = "测试",
                createdAtMillis = records.last().timestampMillis + 60_000L
            )
            brain2.evaluateIncomingLatest(nextRecord)
            assertEquals(1, brain2.getSnapshot().onlineAttempts)
            assertEquals(1, brain2.getSnapshot().onlineHits)

            // Reset wipes training counters cleanly
            brain2.resetBrain()
            assertEquals(0, brain2.getSnapshot().totalTrainedEpochs)
            assertEquals(0, brain2.getSnapshot().onlineAttempts)
        } finally {
            tmpFile.delete()
        }
    }
}
