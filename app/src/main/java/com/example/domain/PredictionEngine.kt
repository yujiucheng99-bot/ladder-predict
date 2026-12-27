package com.example.domain

import com.example.data.LadderOutcome
import com.example.data.LadderRecord
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.roundToInt

data class OutcomeProbability(
    val outcome: LadderOutcome,
    val percentTenths: Int,
    val fraction: Float
) {
    val formattedPercent: String
        get() = "${percentTenths / 10}.${percentTenths % 10}%"
}

data class PredictionResult(
    val probabilities: List<OutcomeProbability>,
    val topPrediction: OutcomeProbability,
    val totalRecords: Int,
    val latestDateTime: String?
)

/**
 * 本地全量记忆多阶序列预测引擎：
 * - 不设历史条数上限，遍历本地 Room 记忆库中按时间升序排列的全部记录
 * - 融合：全局 Dirichlet 平滑分布 + 指数衰减近期分布 + 1~6 阶马尔可夫转移记忆
 *   + 颜色/梯数边际分解转移 + 连出/连长反转记忆
 * - 使用最大余数法保证四个结果百分比精确合计 100.0%
 */
object PredictionEngine {
    private val OUTCOMES = LadderOutcome.entries
    private const val MAX_ORDER = 6
    private const val DIRICHLET_PRIOR = 2.0
    private const val RECENCY_HALF_LIFE = 120.0

    fun predict(records: List<LadderRecord>): PredictionResult {
        val sequence = records
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .mapNotNull { it.outcome }

        val latestTime = records
            .maxWithOrNull(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            ?.dateTimeText
            ?.takeIf { it.isNotBlank() }

        if (sequence.isEmpty()) {
            val uniform = OUTCOMES.map { outcome ->
                OutcomeProbability(
                    outcome = outcome,
                    percentTenths = 250,
                    fraction = 0.25f
                )
            }
            return PredictionResult(
                probabilities = uniform,
                topPrediction = uniform.first(),
                totalRecords = 0,
                latestDateTime = null
            )
        }

        val n = sequence.size
        val idxSeq = IntArray(n) { sequence[it].ordinal }

        // 1. 全量历史频次 (Dirichlet 平滑)
        val globalCounts = DoubleArray(4)
        for (o in idxSeq) globalCounts[o] += 1.0
        val globalDist = normalizeWithPrior(globalCounts, DIRICHLET_PRIOR)

        // 2. 指数时间衰减分布 (保留全部记忆权重，同时适配近期趋势)
        val recencyWeights = DoubleArray(4)
        val decayLambda = kotlin.math.ln(2.0) / RECENCY_HALF_LIFE
        for (i in 0 until n) {
            val distanceFromLatest = (n - 1 - i).toDouble()
            val w = exp(-decayLambda * distanceFromLatest)
            recencyWeights[idxSeq[i]] += w
        }
        val recencyDist = normalizeWithPrior(recencyWeights, DIRICHLET_PRIOR * 0.8)

        // 3. 1~6 阶马尔可夫序列记忆转移 (遍历完整记忆库，不截断)
        val markovDist = DoubleArray(4) { globalDist[it] }
        var totalOrderWeight = 0.0
        val weightedMarkovSum = DoubleArray(4)
        val maxOrderToCheck = minOf(MAX_ORDER, n - 1)
        for (order in 1..maxOrderToCheck) {
            val counts = DoubleArray(4)
            var matchCount = 0.0
            for (endIdx in order until n) {
                var matched = true
                for (offset in 1..order) {
                    if (idxSeq[endIdx - offset] != idxSeq[n - offset]) {
                        matched = false
                        break
                    }
                }
                if (matched) {
                    val recencyBoost = 0.65 + 0.35 * exp(-decayLambda * (n - 1 - endIdx))
                    counts[idxSeq[endIdx]] += recencyBoost
                    matchCount += recencyBoost
                }
            }
            if (matchCount > 0.0) {
                // 高阶匹配权重大，且随支持样本数平滑增强
                val confidence = matchCount / (matchCount + 3.0)
                val orderBaseWeight = when (order) {
                    1 -> 1.0
                    2 -> 1.55
                    3 -> 2.15
                    4 -> 2.85
                    5 -> 3.45
                    else -> 4.0
                }
                val w = orderBaseWeight * confidence
                val dist = normalizeWithPrior(counts, 0.75)
                for (k in 0 until 4) weightedMarkovSum[k] += dist[k] * w
                totalOrderWeight += w
            }
        }
        if (totalOrderWeight > 0.0) {
            for (k in 0 until 4) {
                markovDist[k] = weightedMarkovSum[k] / totalOrderWeight
            }
        }

        // 4. 颜色(蓝/红)与梯数(3/4)边际一阶转移分解
        val colorDist = computeBinaryTransition(
            features = BooleanArray(n) { OUTCOMES[idxSeq[it]].isBlue }
        )
        val ladderDist = computeBinaryTransition(
            features = BooleanArray(n) { OUTCOMES[idxSeq[it]].ladderCount == 3 }
        )
        val factoredRaw = DoubleArray(4)
        for (k in 0 until 4) {
            val outcome = OUTCOMES[k]
            val pColor = if (outcome.isBlue) colorDist.first else colorDist.second
            val pLadder = if (outcome.ladderCount == 3) ladderDist.first else ladderDist.second
            factoredRaw[k] = max(0.0001, pColor * pLadder)
        }
        val factoredDist = normalize(factoredRaw)

        // 5. 当前连出长度(Streak)历史转移记忆
        val streakDist = computeStreakTransition(idxSeq, globalDist)

        // 自适应融合权重：样本越多，序列记忆与转移模型权重越高
        val dataMaturity = (n.toDouble() / (n + 16.0)).coerceIn(0.05, 0.96)
        val wGlobal = 0.24 - 0.10 * dataMaturity
        val wRecency = 0.20 + 0.02 * dataMaturity
        val wMarkov = 0.26 * dataMaturity + 0.12
        val wFactored = 0.18
        val wStreak = 0.12 + 0.06 * dataMaturity

        val blended = DoubleArray(4)
        for (k in 0 until 4) {
            blended[k] =
                wGlobal * globalDist[k] +
                    wRecency * recencyDist[k] +
                    wMarkov * markovDist[k] +
                    wFactored * factoredDist[k] +
                    wStreak * streakDist[k]
        }
        val normalized = normalize(blended)

        // 最大余数法分配整数千分位(tenths)，保证严格总计 100.0%
        val rawTenths = DoubleArray(4) { normalized[it] * 1000.0 }
        val floorTenths = IntArray(4) { rawTenths[it].toInt() }
        var remainder = 1000 - floorTenths.sum()
        val orderByRemainder = (0 until 4).sortedByDescending { rawTenths[it] - floorTenths[it] }
        var ptr = 0
        while (remainder > 0) {
            floorTenths[orderByRemainder[ptr % 4]] += 1
            remainder--
            ptr++
        }

        val probabilities = OUTCOMES.mapIndexed { idx, outcome ->
            OutcomeProbability(
                outcome = outcome,
                percentTenths = floorTenths[idx],
                fraction = (floorTenths[idx] / 1000f).coerceIn(0f, 1f)
            )
        }

        // 并列时取最近一次较靠前出现顺序中的稳定最高项
        val top = probabilities.maxBy { it.percentTenths }
        return PredictionResult(
            probabilities = probabilities,
            topPrediction = top,
            totalRecords = n,
            latestDateTime = latestTime
        )
    }

    private fun computeBinaryTransition(features: BooleanArray): Pair<Double, Double> {
        val n = features.size
        if (n < 2) {
            val trueCount = features.count { it }.toDouble()
            val pTrue = (trueCount + 2.0) / (n + 4.0)
            return pTrue to (1.0 - pTrue)
        }
        val last = features[n - 1]
        var trueNext = 0.0
        var falseNext = 0.0
        for (i in 0 until n - 1) {
            if (features[i] == last) {
                if (features[i + 1]) trueNext += 1.0 else falseNext += 1.0
            }
        }
        val pTrue = (trueNext + 1.5) / (trueNext + falseNext + 3.0)
        return pTrue to (1.0 - pTrue)
    }

    private fun computeStreakTransition(idxSeq: IntArray, fallback: DoubleArray): DoubleArray {
        val n = idxSeq.size
        val last = idxSeq[n - 1]
        var currentStreak = 1
        var i = n - 2
        while (i >= 0 && idxSeq[i] == last) {
            currentStreak++
            i--
        }

        val counts = DoubleArray(4)
        var matches = 0.0
        var runStart = 0
        while (runStart < n - 1) {
            val valAtStart = idxSeq[runStart]
            var runEnd = runStart
            while (runEnd + 1 < n && idxSeq[runEnd + 1] == valAtStart) {
                runEnd++
            }
            val runLen = runEnd - runStart + 1
            if (valAtStart == last && runLen >= currentStreak) {
                val followIdx = runStart + currentStreak
                if (followIdx < n) {
                    counts[idxSeq[followIdx]] += 1.0
                    matches += 1.0
                }
            }
            runStart = runEnd + 1
        }

        if (matches <= 0.0) return fallback
        val dist = normalizeWithPrior(counts, 1.5)
        val alpha = matches / (matches + 5.0)
        return DoubleArray(4) { alpha * dist[it] + (1.0 - alpha) * fallback[it] }
    }

    private fun normalizeWithPrior(counts: DoubleArray, prior: Double): DoubleArray {
        val adjusted = DoubleArray(4) { counts[it] + prior }
        return normalize(adjusted)
    }

    private fun normalize(values: DoubleArray): DoubleArray {
        val sum = values.sum()
        if (sum <= 0.0 || sum.isNaN()) return DoubleArray(4) { 0.25 }
        return DoubleArray(4) { values[it] / sum }
    }
}
