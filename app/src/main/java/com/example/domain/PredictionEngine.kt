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

data class ModelLeaderboardEntry(
    val name: String,
    val hits: Int,
    val total: Int,
    val logLoss: Float
) {
    val hitRateTenths: Int
        get() = if (total > 0) ((hits.toDouble() / total) * 1000.0).toInt().coerceIn(0, 1000) else 250

    val formattedHitRate: String
        get() = "${hitRateTenths / 10}.${hitRateTenths % 10}%"
}

data class BacktestLabReport(
    val totalEvaluated: Int,
    val hits: Int,
    val hitRateTenths: Int,
    val colorHits: Int,
    val ladderHits: Int,
    val logLoss: Float,
    val brierScore: Float,
    val zScore: Float,
    val currentHitStreak: Int,
    val maxHitStreak: Int,
    val maxMissStreak: Int,
    val cumulativeRateCurve: List<Float>,
    val recentHits: List<Boolean>,
    val leaderboard: List<ModelLeaderboardEntry>
) {
    val formattedHitRate: String
        get() = "${hitRateTenths / 10}.${hitRateTenths % 10}%"

    val formattedColorRate: String
        get() = if (totalEvaluated > 0) {
            val t = ((colorHits.toDouble() / totalEvaluated) * 1000.0).toInt().coerceIn(0, 1000)
            "${t / 10}.${t % 10}%"
        } else "—"

    val formattedLadderRate: String
        get() = if (totalEvaluated > 0) {
            val t = ((ladderHits.toDouble() / totalEvaluated) * 1000.0).toInt().coerceIn(0, 1000)
            "${t / 10}.${t % 10}%"
        } else "—"

    val isStatisticallyNotable: Boolean
        get() = totalEvaluated >= 30 && zScore >= 1.96f
}

/**
 * 本地全量无限记忆在线学习预测引擎 (v2 8子模型强化版)：
 * 1. 遍历本地 Room 中按时间升序排列的全部记录（无条数上限）
 * 2. 融合 8 组独立子模型：
 *    - 全局 Dirichlet 平滑分布
 *    - 短期指数衰减分布 (半衰期 30 期)
 *    - 中期指数衰减分布 (半衰期 120 期)
 *    - 1~8 阶马尔可夫序列记忆转移
 *    - 颜色(蓝/红) × 梯数(3/4) 边际转移分解
 *    - 连出长度(Streak)转移记忆
 *    - 在线 Softmax 逻辑回归 (SGD) 权重学习
 *    - 二阶周期转移 (Lag-2 Transition)
 * 3. 在历史样本上执行无泄漏滚动回测(walk-forward)，用实际对数似然自适应加权，
 *    并生成完整的样本外回测实验室报告（含 Z-Score、Log-Loss、Brier 分数与子模型榜单）。
 */
object PredictionEngine {
    private val OUTCOMES = LadderOutcome.entries
    private val MODEL_NAMES = listOf(
        "全局分布",
        "短期衰减(30)",
        "中期衰减(120)",
        "1~8阶马尔可夫",
        "颜色×梯数分解",
        "连出记忆",
        "Softmax SGD",
        "二阶转移(Lag2)"
    )
    private const val MAX_ORDER = 8
    private const val DIRICHLET_PRIOR = 2.0
    private const val SHORT_HALF_LIFE = 30.0
    private const val RECENCY_HALF_LIFE = 120.0
    private const val BACKTEST_WINDOW_MAX = 150
    private const val FEATURE_DIM = 21 // 1 bias + 3*4 lag one-hot + 2 color/ladder + 2 streak + 4 roll10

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

    fun computeBacktestReport(records: List<LadderRecord>): BacktestLabReport? {
        val sortedRecords = records
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .filter { it.outcome != null }
        if (sortedRecords.size < 10) return null

        val idxSeq = IntArray(sortedRecords.size) { sortedRecords[it].outcome!!.ordinal }
        val evalStart = max(8, idxSeq.size - BACKTEST_WINDOW_MAX)
        val numModels = MODEL_NAMES.size
        val modelHits = IntArray(numModels)
        val modelLossSum = DoubleArray(numModels)

        var total = 0
        var hits = 0
        var colorHits = 0
        var ladderHits = 0
        var ensLossSum = 0.0
        var brierSum = 0.0
        var currentHitStreak = 0
        var maxHitStreak = 0
        var currentMissStreak = 0
        var maxMissStreak = 0
        val hitHistory = mutableListOf<Boolean>()
        val rawCurve = mutableListOf<Float>()

        for (targetIdx in evalStart until idxSeq.size) {
            val prefix = idxSeq.copyOfRange(0, targetIdx)
            val target = idxSeq[targetIdx]
            val subPreds = computeSubModelsQuick(prefix)

            val ensDist = blendWithDefaultWeights(subPreds, prefix.size)
            val ensPred = argMax(ensDist)
            val isHit = ensPred == target
            total++
            if (isHit) {
                hits++
                currentHitStreak++
                currentMissStreak = 0
                if (currentHitStreak > maxHitStreak) maxHitStreak = currentHitStreak
            } else {
                currentMissStreak++
                currentHitStreak = 0
                if (currentMissStreak > maxMissStreak) maxMissStreak = currentMissStreak
            }
            if (OUTCOMES[ensPred].isBlue == OUTCOMES[target].isBlue) colorHits++
            if (OUTCOMES[ensPred].ladderCount == OUTCOMES[target].ladderCount) ladderHits++

            ensLossSum += -ln(ensDist[target].coerceIn(1e-5, 0.9999))
            var brier = 0.0
            for (k in 0 until 4) {
                val y = if (k == target) 1.0 else 0.0
                val diff = ensDist[k] - y
                brier += diff * diff
            }
            brierSum += brier

            for (m in 0 until numModels) {
                val p = subPreds[m]
                if (argMax(p) == target) modelHits[m]++
                modelLossSum[m] += -ln(p[target].coerceIn(1e-5, 0.9999))
            }

            hitHistory.add(isHit)
            rawCurve.add(hits.toFloat() / total.toFloat())
        }

        if (total == 0) return null
        val hitRateTenths = ((hits.toDouble() / total) * 1000.0).toInt().coerceIn(0, 1000)
        val expectedHits = total * 0.25
        val stdDev = kotlin.math.sqrt(total * 0.25 * 0.75).coerceAtLeast(1e-6)
        val zScore = ((hits - expectedHits) / stdDev).toFloat()

        val sampledCurve = if (rawCurve.size <= 40) {
            rawCurve
        } else {
            val step = (rawCurve.size - 1).toFloat() / 39f
            List(40) { idx -> rawCurve[(idx * step).toInt().coerceIn(0, rawCurve.lastIndex)] }
        }

        val entries = mutableListOf<ModelLeaderboardEntry>()
        for (m in 0 until numModels) {
            entries.add(
                ModelLeaderboardEntry(
                    name = MODEL_NAMES[m],
                    hits = modelHits[m],
                    total = total,
                    logLoss = (modelLossSum[m] / total).toFloat()
                )
            )
        }
        entries.add(
            ModelLeaderboardEntry(
                name = "8模型融合集成",
                hits = hits,
                total = total,
                logLoss = (ensLossSum / total).toFloat()
            )
        )
        entries.sortWith(compareByDescending<ModelLeaderboardEntry> { it.hits }.thenBy { it.logLoss })

        return BacktestLabReport(
            totalEvaluated = total,
            hits = hits,
            hitRateTenths = hitRateTenths,
            colorHits = colorHits,
            ladderHits = ladderHits,
            logLoss = (ensLossSum / total).toFloat(),
            brierScore = (brierSum / total).toFloat(),
            zScore = zScore,
            currentHitStreak = currentHitStreak,
            maxHitStreak = maxHitStreak,
            maxMissStreak = maxMissStreak,
            cumulativeRateCurve = sampledCurve,
            recentHits = hitHistory.takeLast(20),
            leaderboard = entries
        )
    }

    private fun computeEnsembleDistributionQuick(idxSeq: IntArray): DoubleArray {
        val sub = computeSubModelsQuick(idxSeq)
        return blendWithDefaultWeights(sub, idxSeq.size)
    }

    private fun blendWithDefaultWeights(sub: List<DoubleArray>, n: Int): DoubleArray {
        val maturity = (n.toDouble() / (n + 18.0)).coerceIn(0.05, 0.95)
        // [global, shortRecency, medRecency, markov, factored, streak, sgd, lag2]
        val w = doubleArrayOf(
            0.16 - 0.06 * maturity,
            0.12,
            0.14 + 0.01 * maturity,
            0.18 + 0.05 * maturity,
            0.12,
            0.10 + 0.01 * maturity,
            0.10 - 0.01 * maturity,
            0.08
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

        // 2. 短期指数衰减近期分布 (30 期半衰期)
        val shortWeights = DoubleArray(4)
        val shortLambda = ln(2.0) / SHORT_HALF_LIFE
        for (i in 0 until n) {
            shortWeights[idxSeq[i]] += exp(-shortLambda * (n - 1 - i))
        }
        val shortDist = normalizeWithPrior(shortWeights, DIRICHLET_PRIOR * 0.7)

        // 3. 中期指数衰减近期分布 (120 期半衰期)
        val recencyWeights = DoubleArray(4)
        val decayLambda = ln(2.0) / RECENCY_HALF_LIFE
        for (i in 0 until n) {
            recencyWeights[idxSeq[i]] += exp(-decayLambda * (n - 1 - i))
        }
        val recencyDist = normalizeWithPrior(recencyWeights, DIRICHLET_PRIOR * 0.85)

        // 4. 1~8 阶马尔可夫序列转移记忆
        val markovDist = computeMultiOrderMarkov(idxSeq, globalDist, decayLambda)

        // 5. 颜色(蓝/红) × 梯数(3/4) 边际转移分解
        val colorDist = computeBinaryTransition(BooleanArray(n) { OUTCOMES[idxSeq[it]].isBlue })
        val ladderDist = computeBinaryTransition(BooleanArray(n) { OUTCOMES[idxSeq[it]].ladderCount == 3 })
        val factoredRaw = DoubleArray(4) { k ->
            val outcome = OUTCOMES[k]
            val pColor = if (outcome.isBlue) colorDist.first else colorDist.second
            val pLadder = if (outcome.ladderCount == 3) ladderDist.first else ladderDist.second
            max(0.0001, pColor * pLadder)
        }
        val factoredDist = normalize(factoredRaw)

        // 6. 连出长度(Streak)转移记忆
        val streakDist = computeStreakTransition(idxSeq, globalDist)

        // 7. 在线 Softmax 逻辑回归 (SGD) 序列权重模型
        val sgdDist = computeOnlineSoftmaxModel(idxSeq, globalDist)

        // 8. 二阶周期转移 (Lag-2 Transition: X[t-2] -> X[t])
        val lag2Dist = computeLag2Transition(idxSeq, globalDist)

        return listOf(globalDist, shortDist, recencyDist, markovDist, factoredDist, streakDist, sgdDist, lag2Dist)
    }

    private fun computeLag2Transition(idxSeq: IntArray, fallback: DoubleArray): DoubleArray {
        val n = idxSeq.size
        if (n < 4) return fallback
        val targetLag2 = idxSeq[n - 2]
        val counts = DoubleArray(4)
        var matches = 0.0
        for (i in 2 until n) {
            if (idxSeq[i - 2] == targetLag2) {
                counts[idxSeq[i]] += 1.0
                matches += 1.0
            }
        }
        if (matches <= 0.0) return fallback
        val dist = normalizeWithPrior(counts, 1.5)
        val alpha = matches / (matches + 6.0)
        return DoubleArray(4) { alpha * dist[it] + (1.0 - alpha) * fallback[it] }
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
                    6 -> 3.8
                    7 -> 4.2
                    else -> 4.6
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

        val rollStart = max(0, position - 10)
        val rollLen = (position - rollStart).coerceAtLeast(1).toDouble()
        for (k in rollStart until position) {
            f[17 + idxSeq[k]] += 1.0 / rollLen
        }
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
