package com.example.domain

import com.example.data.LadderOutcome
import com.example.data.LadderRecord
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max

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
    val earliestDateTime: String?,
    val latestDateTime: String?,
    val latestRecord: LadderRecord?,
    val nextIssueNo: String?,
    val nextDateTimeText: String?,
    val backtestHitRateTenths: Int?,
    val backtestSampleCount: Int
) {
    val formattedBacktestRate: String?
        get() = backtestHitRateTenths?.let { "${it / 10}.${it % 10}%" }
}

/**
 * 本地全量无限记忆在线学习预测引擎：
 * 1. 遍历本地 Room 中按时间升序排列的全部记录（无条数上限）
 * 2. 融合多组独立子模型：
 *    - 全局 Dirichlet 平滑分布
 *    - 指数时间衰减近期分布
 *    - 1~6 阶马尔可夫序列记忆转移
 *    - 颜色(蓝/红) × 梯数(3/4) 边际转移分解
 *    - 连出长度(Streak)转移记忆
 *    - 在线 Softmax 逻辑回归 (SGD) 权重学习
 * 3. 在历史样本上执行无泄漏滚动回测(walk-forward)，用实际对数似然自适应加权，
 *    并计算真实样本回测命中率、预计下一期期号与参考时间。
 */
object PredictionEngine {
    private val OUTCOMES = LadderOutcome.entries
    private const val MAX_ORDER = 6
    private const val DIRICHLET_PRIOR = 2.0
    private const val RECENCY_HALF_LIFE = 120.0
    private const val BACKTEST_WINDOW_MAX = 80
    private const val FEATURE_DIM = 17 // 1 bias + 3*4 lag one-hot + 2 color/ladder + 2 streak features

    fun predict(records: List<LadderRecord>): PredictionResult {
        val sortedRecords = records
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .filter { it.outcome != null }

        val latestRecord = sortedRecords.lastOrNull()
        val earliestTime = sortedRecords.firstOrNull()?.dateTimeText?.takeIf { it.isNotBlank() }
        val latestTime = latestRecord?.dateTimeText?.takeIf { it.isNotBlank() }
        val nextIssue = latestRecord?.let { computeNextIssueNo(it.issueNo) }
        val nextTime = latestRecord?.let { computeNextDateTime(it.timestampMillis) }

        if (sortedRecords.isEmpty()) {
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
                earliestDateTime = null,
                latestDateTime = null,
                latestRecord = null,
                nextIssueNo = null,
                nextDateTimeText = null,
                backtestHitRateTenths = null,
                backtestSampleCount = 0
            )
        }

        val idxSeq = IntArray(sortedRecords.size) { sortedRecords[it].outcome!!.ordinal }
        val finalDistribution = computeAdaptiveEnsemble(idxSeq)

        // 无泄漏滚动回测（最近最多 80 期，至少需要 6 期前缀才开始评估）
        val evalStart = max(6, idxSeq.size - BACKTEST_WINDOW_MAX)
        var backtestHits = 0
        var backtestCount = 0
        if (idxSeq.size > 6) {
            for (targetIdx in evalStart until idxSeq.size) {
                val prefix = idxSeq.copyOfRange(0, targetIdx)
                val dist = computeEnsembleDistributionQuick(prefix)
                val predClass = argMax(dist)
                if (predClass == idxSeq[targetIdx]) {
                    backtestHits++
                }
                backtestCount++
            }
        }
        val backtestTenths = if (backtestCount > 0) {
            ((backtestHits.toDouble() / backtestCount) * 1000.0).toInt().coerceIn(0, 1000)
        } else {
            null
        }

        val probabilities = toNormalizedProbabilities(finalDistribution)
        val top = probabilities.maxBy { it.percentTenths }
        return PredictionResult(
            probabilities = probabilities,
            topPrediction = top,
            totalRecords = idxSeq.size,
            earliestDateTime = earliestTime,
            latestDateTime = latestTime,
            latestRecord = latestRecord,
            nextIssueNo = nextIssue,
            nextDateTimeText = nextTime,
            backtestHitRateTenths = backtestTenths,
            backtestSampleCount = backtestCount
        )
    }

    private fun computeAdaptiveEnsemble(idxSeq: IntArray): DoubleArray {
        val n = idxSeq.size
        val subDists = computeSubModels(idxSeq)

        // 若历史足够长，使用滚动对数似然自适应调整各子模型权重
        if (n >= 16) {
            val numModels = subDists.size
            val logLikelihood = DoubleArray(numModels)
            val start = max(8, n - 60)
            for (t in start until n) {
                val prefix = idxSeq.copyOfRange(0, t)
                val target = idxSeq[t]
                val preds = computeSubModelsQuick(prefix)
                for (m in 0 until numModels) {
                    val p = preds[m][target].coerceIn(0.01, 0.99)
                    logLikelihood[m] += ln(p)
                }
            }
            val maxLl = logLikelihood.max()
            val weights = DoubleArray(numModels) { exp((logLikelihood[it] - maxLl) * 0.45) }
            val wSum = weights.sum().coerceAtLeast(1e-9)

            val blended = DoubleArray(4)
            for (m in 0 until numModels) {
                val wm = weights[m] / wSum
                for (k in 0 until 4) {
                    blended[k] += wm * subDists[m][k]
                }
            }
            return normalize(blended)
        }

        return computeEnsembleDistributionQuick(idxSeq)
    }

    private fun computeEnsembleDistributionQuick(idxSeq: IntArray): DoubleArray {
        val n = idxSeq.size
        val sub = computeSubModelsQuick(idxSeq)
        val maturity = (n.toDouble() / (n + 18.0)).coerceIn(0.05, 0.95)
        // [global, recency, markov, factored, streak, sgd]
        val w = doubleArrayOf(
            0.20 - 0.08 * maturity,
            0.18 + 0.02 * maturity,
            0.20 + 0.06 * maturity,
            0.16,
            0.12 + 0.02 * maturity,
            0.14 - 0.02 * maturity
        )
        val blended = DoubleArray(4)
        for (m in sub.indices) {
            for (k in 0 until 4) blended[k] += w[m] * sub[m][k]
        }
        return normalize(blended)
    }

    private fun computeSubModels(idxSeq: IntArray): List<DoubleArray> = computeSubModelsQuick(idxSeq)

    private fun computeSubModelsQuick(idxSeq: IntArray): List<DoubleArray> {
        val n = idxSeq.size

        // 1. 全局 Dirichlet 平滑分布
        val globalCounts = DoubleArray(4)
        for (o in idxSeq) globalCounts[o] += 1.0
        val globalDist = normalizeWithPrior(globalCounts, DIRICHLET_PRIOR)

        // 2. 指数时间衰减近期分布
        val recencyWeights = DoubleArray(4)
        val decayLambda = ln(2.0) / RECENCY_HALF_LIFE
        for (i in 0 until n) {
            recencyWeights[idxSeq[i]] += exp(-decayLambda * (n - 1 - i))
        }
        val recencyDist = normalizeWithPrior(recencyWeights, DIRICHLET_PRIOR * 0.85)

        // 3. 1~6 阶马尔可夫序列转移记忆
        val markovDist = computeMultiOrderMarkov(idxSeq, globalDist, decayLambda)

        // 4. 颜色(蓝/红) × 梯数(3/4) 边际转移分解
        val colorDist = computeBinaryTransition(BooleanArray(n) { OUTCOMES[idxSeq[it]].isBlue })
        val ladderDist = computeBinaryTransition(BooleanArray(n) { OUTCOMES[idxSeq[it]].ladderCount == 3 })
        val factoredRaw = DoubleArray(4) { k ->
            val outcome = OUTCOMES[k]
            val pColor = if (outcome.isBlue) colorDist.first else colorDist.second
            val pLadder = if (outcome.ladderCount == 3) ladderDist.first else ladderDist.second
            max(0.0001, pColor * pLadder)
        }
        val factoredDist = normalize(factoredRaw)

        // 5. 连出长度(Streak)转移记忆
        val streakDist = computeStreakTransition(idxSeq, globalDist)

        // 6. 在线 Softmax 逻辑回归 (SGD) 序列权重模型
        val sgdDist = computeOnlineSoftmaxModel(idxSeq, globalDist)

        return listOf(globalDist, recencyDist, markovDist, factoredDist, streakDist, sgdDist)
    }

    private fun computeMultiOrderMarkov(
        idxSeq: IntArray,
        fallback: DoubleArray,
        decayLambda: Double
    ): DoubleArray {
        val n = idxSeq.size
        val weightedSum = DoubleArray(4)
        var totalWeight = 0.0
        val maxOrder = minOf(MAX_ORDER, n - 1)
        for (order in 1..maxOrder) {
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
                    val recencyBoost = 0.60 + 0.40 * exp(-decayLambda * (n - 1 - endIdx))
                    counts[idxSeq[endIdx]] += recencyBoost
                    matchCount += recencyBoost
                }
            }
            if (matchCount > 0.0) {
                val confidence = matchCount / (matchCount + 3.0)
                val baseWeight = when (order) {
                    1 -> 1.0
                    2 -> 1.5
                    3 -> 2.1
                    4 -> 2.7
                    5 -> 3.3
                    else -> 3.8
                }
                val w = baseWeight * confidence
                val dist = normalizeWithPrior(counts, 0.8)
                for (k in 0 until 4) weightedSum[k] += dist[k] * w
                totalWeight += w
            }
        }
        if (totalWeight <= 0.0) return fallback
        return DoubleArray(4) { weightedSum[it] / totalWeight }
    }

    private fun computeOnlineSoftmaxModel(idxSeq: IntArray, fallback: DoubleArray): DoubleArray {
        val n = idxSeq.size
        if (n < 4) return fallback

        val weights = Array(4) { DoubleArray(FEATURE_DIM) }
        val learningRate = 0.08
        val l2Decay = 0.004

        for (t in 3 until n) {
            val features = buildFeatures(idxSeq, t)
            val probs = softmaxPredict(weights, features)
            val target = idxSeq[t]
            val lr = learningRate / (1.0 + 0.002 * (t - 3))
            for (c in 0 until 4) {
                val err = probs[c] - if (c == target) 1.0 else 0.0
                for (j in 0 until FEATURE_DIM) {
                    weights[c][j] -= lr * (err * features[j] + l2Decay * weights[c][j])
                }
            }
        }
        return softmaxPredict(weights, buildFeatures(idxSeq, n))
    }

    private fun buildFeatures(idxSeq: IntArray, position: Int): DoubleArray {
        val f = DoubleArray(FEATURE_DIM)
        f[0] = 1.0 // bias
        val lag1 = idxSeq[position - 1]
        val lag2 = idxSeq[position - 2]
        val lag3 = idxSeq[position - 3]
        f[1 + lag1] = 1.0
        f[5 + lag2] = 1.0
        f[9 + lag3] = 1.0

        val prev = OUTCOMES[lag1]
        f[13] = if (prev.isBlue) 1.0 else -1.0
        f[14] = if (prev.ladderCount == 3) 1.0 else -1.0

        var sameOutcomeRun = 1
        var i = position - 2
        while (i >= 0 && idxSeq[i] == lag1 && sameOutcomeRun < 6) {
            sameOutcomeRun++
            i--
        }
        f[15] = sameOutcomeRun / 6.0

        var sameColorRun = 1
        i = position - 2
        while (i >= 0 && OUTCOMES[idxSeq[i]].isBlue == prev.isBlue && sameColorRun < 6) {
            sameColorRun++
            i--
        }
        f[16] = sameColorRun / 6.0
        return f
    }

    private fun softmaxPredict(weights: Array<DoubleArray>, features: DoubleArray): DoubleArray {
        val logits = DoubleArray(4)
        for (c in 0 until 4) {
            var sum = 0.0
            for (j in 0 until FEATURE_DIM) {
                sum += weights[c][j] * features[j]
            }
            logits[c] = sum
        }
        val maxLogit = logits.max()
        val exps = DoubleArray(4) { exp((logits[it] - maxLogit).coerceIn(-10.0, 10.0)) }
        return normalize(exps)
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
            while (runEnd + 1 < n && idxSeq[runEnd + 1] == valAtStart) runEnd++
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

    fun toNormalizedProbabilities(normalized: DoubleArray): List<OutcomeProbability> {
        val safe = normalize(normalized)
        val rawTenths = DoubleArray(4) { safe[it] * 1000.0 }
        val floorTenths = IntArray(4) { rawTenths[it].toInt() }
        var remainder = 1000 - floorTenths.sum()
        val rankedIdx = (0 until 4).sortedByDescending { rawTenths[it] - floorTenths[it] }
        var ptr = 0
        while (remainder > 0) {
            floorTenths[rankedIdx[ptr % 4]] += 1
            remainder--
            ptr++
        }
        return OUTCOMES.mapIndexed { idx, outcome ->
            OutcomeProbability(
                outcome = outcome,
                percentTenths = floorTenths[idx],
                fraction = (floorTenths[idx] / 1000f).coerceIn(0f, 1f)
            )
        }
    }

    fun computeNextIssueNo(issueNo: String): String? {
        val digits = issueNo.filter { it.isDigit() }
        if (digits.length < 8) return null
        val big = digits.toLongOrNull() ?: return null
        return (big + 1L).toString().padStart(digits.length, '0')
    }

    fun computeNextDateTime(timestampMillis: Long): String {
        val sdf = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)
        return sdf.format(Date(timestampMillis + 60_000L))
    }

    private fun argMax(values: DoubleArray): Int {
        var bestIdx = 0
        for (i in 1 until values.size) {
            if (values[i] > values[bestIdx]) bestIdx = i
        }
        return bestIdx
    }

    private fun normalizeWithPrior(counts: DoubleArray, prior: Double): DoubleArray {
        return normalize(DoubleArray(4) { counts[it] + prior })
    }

    private fun normalize(values: DoubleArray): DoubleArray {
        val sum = values.sum()
        if (sum <= 0.0 || sum.isNaN()) return DoubleArray(4) { 0.25 }
        return DoubleArray(4) { values[it] / sum }
    }
}
