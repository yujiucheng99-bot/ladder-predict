package com.example

import com.example.recognition.LocalScreenshotRecognizer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ScrollOcrRecoveryTest {

    @Test
    fun recoversExactAndMotionBlurredIssueNumbers() {
        assertEquals("202612290125", LocalScreenshotRecognizer.extractIssueNoFuzzy("No.202612290125"))
        assertEquals("202612290125", LocalScreenshotRecognizer.extractIssueNoFuzzy("No.2O26l229O12S"))
        assertEquals("202612290182", LocalScreenshotRecognizer.extractIssueNoFuzzy("N0. 2026I22901BZ"))
        assertEquals("202612290691", LocalScreenshotRecognizer.extractIssueNoFuzzy("No.202612290Gq1"))
    }

    @Test
    fun rejectsNonIssueGarbageAfterNormalization() {
        assertNull(LocalScreenshotRecognizer.extractIssueNoFuzzy("No.1234567890"))
        assertNull(LocalScreenshotRecognizer.extractIssueNoFuzzy("余额: 0.55"))
        assertNull(LocalScreenshotRecognizer.extractIssueNoFuzzy("No.HELLO"))
    }
}
