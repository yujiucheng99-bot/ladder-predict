package com.example.domain

import com.example.data.LadderOutcome
import com.example.data.LadderRecord
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.sqrt

data class OutcomeCountStat(
    val outcome: LadderOutcome,
    val count: Int,
    val ratio: Float
)

data class LagCorrelation(
    val lag: Int,
    val colorCorr: Float,
    val ladderCorr: Float,
    val isNotable: Boolean
)

enum class RandomnessVerdict(val label: String) {
    RANDOM_LIKE("高度接近真随机"),
    MILD_DEVIATION("存在轻微波动"),
    SIGNIFICANT_BIAS("检测到显著偏离")
}

data class RngDiagnosticsReport(
    val sampleCount: Int,
    val chiSquare: Float,
    val chiSquarePValue: Float,
    val colorRunsZ: Float,
    val ladderRunsZ: Float,
    val shannonEntropyBits: Float,
    val conditionalEntropyBits: Float,
    val significanceThreshold: Float,
    val outcomeStats: List<OutcomeCountStat>,
    val lagCorrelations: List<LagCorrelation>,
    val verdict: RandomnessVerdict,
    val summaryText: String
)

/**
 * 真实随机性统计体检引擎（Chi-Square 卡方、Wald-Wolfowitz 游程检验、1~10 阶自相关与信息熵）。
 * 用于客观验证历史数据是否真的存在可学习的非随机规律，避免把随机波动误当成「必胜模式」。
 */
object RngDiagnosticsEngine {

    fun analyze(records: List<LadderRecord>): RngDiagnosticsReport? {
        val valid = records
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .mapNotNull { it.outcome }

        val n = valid.size
        if (n < 20) return null

        // 1. 四项分布与卡方检验 (df = 3)
        val counts = IntArray(4)
        for (o in valid) counts[o.ordinal]++
        val expected = n / 4.0
        var chiSq = 0.0
        for (k in 0 until 4) {
            val diff = counts[k] - expected
            chiSq += (diff * diff) / expected
        }
        val pValue = chiSquareDf3PValue(chiSq)

        val stats = LadderOutcome.entries.mapIndexed { idx, out ->
            OutcomeCountStat(
                outcome = out,
                count = counts[idx],
                ratio = counts[idx].toFloat() / n.toFloat()
            )
        }

        // 2. 游程检验 (单/双 颜色 与 3/4 梯数)
        val colorRunsZ = computeRunsZScore(BooleanArray(n) { valid[it].isBlue })
        val ladderRunsZ = computeRunsZScore(BooleanArray(n) { valid[it].ladderCount == 3 })

        // 3. 1~10 阶自相关系数
        val colorSeries = DoubleArray(n) { if (valid[it].isBlue) 1.0 else -1.0 }
        val ladderSeries = DoubleArray(n) { if (valid[it].ladderCount == 3) 1.0 else -1.0 }
        val threshold = (1.96 / sqrt(n.toDouble())).toFloat()
        val maxLag = minOf(10, n / 4)
        var notableLagCount = 0
        var strongestLag = 0
        var strongestCorr = 0f

        val lags = (1..maxLag).map { lag ->
            val cc = autocorrelation(colorSeries, lag).toFloat()
            val lc = autocorrelation(ladderSeries, lag).toFloat()
            val peak = max(abs(cc), abs(lc))
            val notable = peak >= threshold
            if (notable) {
                notableLagCount++
                if (peak > strongestCorr) {
                    strongestCorr = peak
                    strongestLag = lag
                }
            }
            LagCorrelation(
                lag = lag,
                colorCorr = cc,
                ladderCorr = lc,
                isNotable = notable
            )
        }

        // 4. Shannon 熵 & 一阶条件熵 H(X_t | X_{t-1})（满分均为 2.000 bits）
        var entropy = 0.0
        for (k in 0 until 4) {
            if (counts[k] > 0) {
                val p = counts[k].toDouble() / n.toDouble()
                entropy -= p * (ln(p) / ln(2.0))
            }
        }

        val trans = Array(4) { IntArray(4) }
        val prevCounts = IntArray(4)
        for (i in 1 until n) {
            val prev = valid[i - 1].ordinal
            val curr = valid[i].ordinal
            trans[prev][curr]++
            prevCounts[prev]++
        }
        val transTotal = (n - 1).toDouble()
        var condEntropy = 0.0
        for (pIdx in 0 until 4) {
            val pc = prevCounts[pIdx]
            if (pc == 0) continue
            val pPrev = pc.toDouble() / transTotal
            var rowH = 0.0
            for (cIdx in 0 until 4) {
                val tc = trans[pIdx][cIdx]
                if (tc > 0) {
                    val pCond = tc.toDouble() / pc.toDouble()
                    rowH -= pCond * (ln(pCond) / ln(2.0))
                }
            }
            condEntropy += pPrev * rowH
        }

        // 5. 综合诚实判定
        val strongChi = pValue < 0.01
        val mildChi = pValue < 0.05
        val strongRuns = abs(colorRunsZ) >= 2.58f || abs(ladderRunsZ) >= 2.58f
        val mildRuns = abs(colorRunsZ) >= 1.96f || abs(ladderRunsZ) >= 1.96f

        val verdict = when {
            strongChi || strongRuns || notableLagCount >= 2 -> RandomnessVerdict.SIGNIFICANT_BIAS
            mildChi || mildRuns || notableLagCount >= 1 -> RandomnessVerdict.MILD_DEVIATION
            else -> RandomnessVerdict.RANDOM_LIKE
        }

        val summary = when (verdict) {
            RandomnessVerdict.RANDOM_LIKE ->
                "在全部 $n 期记录中，四项分布、连开游程与 1~$maxLag 阶相关性均落在正常随机置信区间内。"
            RandomnessVerdict.MILD_DEVIATION -> buildString {
                append("检测到轻微统计波动")
                if (strongestLag > 0) append("（滞后 $strongestLag 期相关系数 ${String.format("%.2f", strongestCorr)}）")
                append("，小样本下随机也可能出现，建议继续累积观察。")
            }
            RandomnessVerdict.SIGNIFICANT_BIAS -> buildString {
                append("历史 $n 期显示显著偏离均匀随机")
                if (strongChi) append("（分布 p=${String.format("%.4f", pValue)}）")
                if (strongRuns) append("（游程检验异常）")
                if (notableLagCount >= 2) append("（$notableLagCount 个滞后阶超过 95% 阈值）")
                append("，注意历史偏离不代表未来必然延续。")
            }
        }

        return RngDiagnosticsReport(
            sampleCount = n,
            chiSquare = chiSq.toFloat(),
            chiSquarePValue = pValue.toFloat(),
            colorRunsZ = colorRunsZ,
            ladderRunsZ = ladderRunsZ,
            shannonEntropyBits = entropy.toFloat(),
            conditionalEntropyBits = condEntropy.toFloat(),
            significanceThreshold = threshold,
            outcomeStats = stats,
            lagCorrelations = lags,
            verdict = verdict,
            summaryText = summary
        )
    }

    private fun computeRunsZScore(series: BooleanArray): Float {
        val n = series.size
        if (n < 10) return 0f
        var n1 = 0
        var runs = 1
        for (i in 0 until n) {
            if (series[i]) n1++
            if (i > 0 && series[i] != series[i - 1]) runs++
        }
        val n2 = n - n1
        if (n1 == 0 || n2 == 0) return 0f
        val expectedRuns = (2.0 * n1 * n2) / n + 1.0
        val variance = (2.0 * n1 * n2 * (2.0 * n1 * n2 - n)) / (n.toDouble() * n * (n - 1))
        if (variance <= 1e-9) return 0f
        return ((runs - expectedRuns) / sqrt(variance)).toFloat()
    }

    private fun autocorrelation(series: DoubleArray, lag: Int): Double {
        val n = series.size
        if (lag <= 0 || lag >= n) return 0.0
        val mean = series.average()
        var num = 0.0
        var den = 0.0
        for (i in 0 until n) {
            val d = series[i] - mean
            den += d * d
        }
        if (den <= 1e-9) return 0.0
        for (i in lag until n) {
            num += (series[i] - mean) * (series[i - lag] - mean)
        }
        return (num / den).coerceIn(-1.0, 1.0)
    }

    /**
     * 自由度 df=3 卡方分布右尾精确 p 值公式：
     * P(χ²_3 >= x) = erfc(sqrt(x/2)) + sqrt(2x/π) * exp(-x/2)
     */
    private fun chiSquareDf3PValue(x: Double): Double {
        if (x <= 0.0) return 1.0
        val t = sqrt(x * 0.5)
        return (erfcApprox(t) + sqrt((2.0 * x) / PI) * exp(-x * 0.5)).coerceIn(0.0, 1.0)
    }

    // Abramowitz and Stegun 7.1.26 (误差 < 1.5e-7)
    private fun erfcApprox(x: Double): Double {
        val z = abs(x)
        val t = 1.0 / (1.0 + 0.5 * z)
        val ans = t * exp(
            -z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
                t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
                t * (-0.82215223 + t * 0.17087277))))))))
        )
        return if (x >= 0.0) ans else 2.0 - ans
    }
}
