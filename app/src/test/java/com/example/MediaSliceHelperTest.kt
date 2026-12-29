package com.example

import com.example.recognition.MediaSliceHelper
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class MediaSliceHelperTest {

    @Test
    fun normalScreenshotStaysSingleSlice() {
        val slices = MediaSliceHelper.computeVerticalSlices(srcWidth = 1440, srcHeight = 3120)
        assertEquals(1, slices.size)
        assertEquals(0, slices[0].top)
        assertEquals(3120, slices[0].bottom)
    }

    @Test
    fun ultraTallScrollingScreenshotSplitsWithFullCardOverlap() {
        // 真实用户上传的三星 S24+ 滚动截图尺寸: 1440 x 12979
        val slices = MediaSliceHelper.computeVerticalSlices(srcWidth = 1440, srcHeight = 12979)
        assertTrue("Expected at least 5 slices for 1440x12979, got ${slices.size}", slices.size >= 5)
        assertEquals(0, slices.first().top)
        assertEquals(12979, slices.last().bottom)

        // 确保每相邻两片之间都有足够重叠（大于一张开奖卡片高度 ~360px）
        for (i in 0 until slices.size - 1) {
            val overlap = slices[i].bottom - slices[i + 1].top
            assertTrue("Overlap between slice $i and ${i + 1} should be >= 400px, got $overlap", overlap >= 400)
            assertTrue("Slices must progress forward", slices[i + 1].top > slices[i].top)
        }
    }
}
