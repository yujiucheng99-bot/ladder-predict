package com.example.ai

import com.example.data.LadderOutcome
import com.example.data.LadderRecord
import java.io.File
import java.util.Random
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * 异构模型家族 #2：时序滑动窗口残差多层感知机（Temporal Window Residual MLP + ReLU + Adam）。
 * 与循环网络（GRU）不同，它同时平铺观察过去 16 期的全部符号、颜色、梯数、交替及多尺度频次，
 * 能够直接学习跨周期的交互关系（如 t-3 与 t-7 组合）而无循环梯度衰减。
 */
class TemporalMlpBrain(
    private val storageFile: File? = null,
    seed: Long = 20261299L,
    val lagWindow: Int = 16,
    private val hidden1: Int = 48,
    private val hidden2: Int = 24,
    private val l2Decay: Double = 0.0012,
    val displayName: String = "时序MLP"
) {
    // 每期 4(one-hot) + 1(color) + 1(ladder) = 6 维，外加 6 维全局窗口摘要（4频次 + 连出 + 交替率）
    private val inputDim = lagWindow * 6 + 6
    private val outputDim = 4
    private val gradClip = 2.0

    private var w1 = DoubleArray(hidden1 * inputDim)
    private var b1 = DoubleArray(hidden1)
    private var w2 = DoubleArray(hidden2 * hidden1)
    private var b2 = DoubleArray(hidden2)
    private var wo = DoubleArray(outputDim * hidden2)
    private var bo = DoubleArray(outputDim)

    // Adam buffers
    private var mw1 = DoubleArray(w1.size); private var vw1 = DoubleArray(w1.size)
    private var mb1 = DoubleArray(b1.size); private var vb1 = DoubleArray(b1.size)
    private var mw2 = DoubleArray(w2.size); private var vw2 = DoubleArray(w2.size)
    private var mb2 = DoubleArray(b2.size); private var vb2 = DoubleArray(b2.size)
    private var mwo = DoubleArray(wo.size); private var vwo = DoubleArray(wo.size)
    private var mbo = DoubleArray(bo.size); private var vbo = DoubleArray(bo.size)
    private var adamStep = 0

    private var totalTrainedEpochs = 0
    private var valAccTenths: Int? = null
    private var valLogLoss: Float? = null

    private val rng = Random(seed)

    val parameterCount: Int
        get() = w1.size + b1.size + w2.size + b2.size + wo.size + bo.size

    init {
        if (!loadFromDisk()) {
            initializeWeights()
        }
    }

    @Synchronized
    private fun initializeWeights() {
        fillHe(w1, inputDim)
        fillHe(w2, hidden1)
        fillHe(wo, hidden2)
        b1.fill(0.0); b2.fill(0.0); bo.fill(0.0)
        resetAdam()
    }

    private fun fillHe(arr: DoubleArray, fanIn: Int) {
        val scale = sqrt(2.0 / fanIn.coerceAtLeast(1))
        for (i in arr.indices) {
            arr[i] = (rng.nextGaussian() * scale).coerceIn(-scale * 2.5, scale * 2.5)
        }
    }

    private fun resetAdam() {
        mw1.fill(0.0); vw1.fill(0.0); mb1.fill(0.0); vb1.fill(0.0)
        mw2.fill(0.0); vw2.fill(0.0); mb2.fill(0.0); vb2.fill(0.0)
        mwo.fill(0.0); vwo.fill(0.0); mbo.fill(0.0); vbo.fill(0.0)
        adamStep = 0
    }

    @Synchronized
    fun reset() {
        initializeWeights()
        totalTrainedEpochs = 0
        valAccTenths = null
        valLogLoss = null
        storageFile?.delete()
    }

    @Synchronized
    fun reloadFromDisk(): Boolean = loadFromDisk()

    @Synchronized
    fun getStats(): Triple<Int, Int?, Float?> = Triple(totalTrainedEpochs, valAccTenths, valLogLoss)

    @Synchronized
    fun train(
        recordsChronological: List<LadderRecord>,
        epochs: Int = 25,
        baseLr: Double = 0.008,
        onProgress: ((epoch: Int, total: Int, loss: Float) -> Unit)? = null
    ): Float {
        val valid = recordsChronological
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .mapNotNull { it.outcome }
        if (valid.size < 4) return 1.3863f

        val totalSamples = valid.size - 1
        val valCount = if (totalSamples >= 15) min(60, max(3, (totalSamples * 0.2).toInt())) else 0
        val trainEnd = totalSamples - valCount

        val xAll = Array(totalSamples) { t -> buildWindowVector(valid, t + 1) }
        val yAll = IntArray(totalSamples) { valid[it + 1].ordinal }

        val gw1 = DoubleArray(w1.size); val gb1 = DoubleArray(b1.size)
        val gw2 = DoubleArray(w2.size); val gb2 = DoubleArray(b2.size)
        val gwo = DoubleArray(wo.size); val gbo = DoubleArray(outputDim)

        val effectiveEpochs = epochs.coerceIn(1, 200)
        val batchSize = 32
        var lastLoss = 1.3863

        for (ep in 1..effectiveEpochs) {
            val lrDecay = 0.5 * (1.0 + cos(PI * (ep - 1).toDouble() / effectiveEpochs.toDouble()))
            val lr = baseLr * (0.2 + 0.8 * lrDecay)
            var epLoss = 0.0
            var epCount = 0

            var start = 0
            while (start < trainEnd) {
                val end = min(trainEnd, start + batchSize)
                gw1.fill(0.0); gb1.fill(0.0)
                gw2.fill(0.0); gb2.fill(0.0)
                gwo.fill(0.0); gbo.fill(0.0)

                for (idx in start until end) {
                    val x = xAll[idx]
                    val target = yAll[idx]

                    val h1Pre = DoubleArray(hidden1)
                    val h1Act = DoubleArray(hidden1)
                    for (i in 0 until hidden1) {
                        var sum = b1[i]
                        val off = i * inputDim
                        for (j in 0 until inputDim) sum += w1[off + j] * x[j]
                        h1Pre[i] = sum
                        h1Act[i] = if (sum > 0.0) sum else 0.05 * sum // Leaky ReLU
                    }

                    val h2Pre = DoubleArray(hidden2)
                    val h2Act = DoubleArray(hidden2)
                    for (i in 0 until hidden2) {
                        var sum = b2[i]
                        val off = i * hidden1
                        for (j in 0 until hidden1) sum += w2[off + j] * h1Act[j]
                        h2Pre[i] = sum
                        h2Act[i] = if (sum > 0.0) sum else 0.05 * sum
                    }

                    val logits = DoubleArray(outputDim)
                    for (o in 0 until outputDim) {
                        var sum = bo[o]
                        val off = o * hidden2
                        for (j in 0 until hidden2) sum += wo[off + j] * h2Act[j]
                        logits[o] = sum
                    }
                    val probs = softmax(logits)
                    epLoss += -ln(probs[target].coerceIn(1e-7, 1.0))
                    epCount++

                    // Backprop
                    val dh2 = DoubleArray(hidden2)
                    for (o in 0 until outputDim) {
                        val dl = probs[o] - if (o == target) 1.0 else 0.0
                        gbo[o] += dl
                        val off = o * hidden2
                        for (j in 0 until hidden2) {
                            gwo[off + j] += dl * h2Act[j]
                            dh2[j] += wo[off + j] * dl
                        }
                    }

                    val dh1 = DoubleArray(hidden1)
                    for (i in 0 until hidden2) {
                        val slope = if (h2Pre[i] > 0.0) 1.0 else 0.05
                        val dPre = dh2[i] * slope
                        gb2[i] += dPre
                        val off = i * hidden1
                        for (j in 0 until hidden1) {
                            gw2[off + j] += dPre * h1Act[j]
                            dh1[j] += w2[off + j] * dPre
                        }
                    }

                    for (i in 0 until hidden1) {
                        val slope = if (h1Pre[i] > 0.0) 1.0 else 0.05
                        val dPre = dh1[i] * slope
                        gb1[i] += dPre
                        val off = i * inputDim
                        for (j in 0 until inputDim) {
                            gw1[off + j] += dPre * x[j]
                        }
                    }
                }

                val invB = 1.0 / (end - start).coerceAtLeast(1)
                clipAndScale(gw1, invB); clipAndScale(gb1, invB)
                clipAndScale(gw2, invB); clipAndScale(gb2, invB)
                clipAndScale(gwo, invB); clipAndScale(gbo, invB)

                adamStep++
                adamUpdate(w1, gw1, mw1, vw1, lr, l2Decay)
                adamUpdate(b1, gb1, mb1, vb1, lr, 0.0)
                adamUpdate(w2, gw2, mw2, vw2, lr, l2Decay)
                adamUpdate(b2, gb2, mb2, vb2, lr, 0.0)
                adamUpdate(wo, gwo, mwo, vwo, lr, l2Decay)
                adamUpdate(bo, gbo, mbo, vbo, lr, 0.0)

                start += batchSize
            }

            lastLoss = if (epCount > 0) epLoss / epCount else 1.3863
            totalTrainedEpochs++
            onProgress?.invoke(ep, effectiveEpochs, lastLoss.toFloat())
        }

        if (valCount > 0) {
            var hits = 0
            var llSum = 0.0
            for (idx in trainEnd until totalSamples) {
                val p = forward(xAll[idx])
                var best = 0
                for (c in 1 until 4) if (p[c] > p[best]) best = c
                if (best == yAll[idx]) hits++
                llSum += -ln(p[yAll[idx]].coerceIn(1e-7, 1.0))
            }
            valAccTenths = ((hits.toDouble() / valCount) * 1000.0).toInt().coerceIn(0, 1000)
            valLogLoss = (llSum / valCount).toFloat()
        }

        saveToDisk()
        return lastLoss.toFloat()
    }

    @Synchronized
    fun predictRawDistribution(recordsChronological: List<LadderRecord>): DoubleArray {
        val valid = recordsChronological
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .mapNotNull { it.outcome }
        if (valid.isEmpty()) return DoubleArray(outputDim) { 0.25 }
        return forward(buildWindowVector(valid, valid.size))
    }

    @Synchronized
    fun getValidationPredictions(recordsChronological: List<LadderRecord>): Pair<List<DoubleArray>, IntArray> {
        val valid = recordsChronological
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .mapNotNull { it.outcome }
        if (valid.size < 16) return emptyList<DoubleArray>() to IntArray(0)
        val totalSamples = valid.size - 1
        val valCount = min(60, max(3, (totalSamples * 0.2).toInt()))
        val start = totalSamples - valCount
        val preds = ArrayList<DoubleArray>(valCount)
        val targets = IntArray(valCount)
        for (i in 0 until valCount) {
            preds.add(forward(buildWindowVector(valid, start + i + 1)))
            targets[i] = valid[start + i + 1].ordinal
        }
        return preds to targets
    }

    private fun forward(x: DoubleArray): DoubleArray {
        val h1 = DoubleArray(hidden1)
        for (i in 0 until hidden1) {
            var sum = b1[i]
            val off = i * inputDim
            for (j in 0 until inputDim) sum += w1[off + j] * x[j]
            h1[i] = if (sum > 0.0) sum else 0.05 * sum
        }
        val h2 = DoubleArray(hidden2)
        for (i in 0 until hidden2) {
            var sum = b2[i]
            val off = i * hidden1
            for (j in 0 until hidden1) sum += w2[off + j] * h1[j]
            h2[i] = if (sum > 0.0) sum else 0.05 * sum
        }
        val logits = DoubleArray(outputDim)
        for (o in 0 until outputDim) {
            var sum = bo[o]
            val off = o * hidden2
            for (j in 0 until hidden2) sum += wo[off + j] * h2[j]
            logits[o] = sum
        }
        return softmax(logits)
    }

    private fun buildWindowVector(outcomes: List<LadderOutcome>, endExclusive: Int): DoubleArray {
        val vec = DoubleArray(inputDim)
        val counts = IntArray(4)
        var altCount = 0
        var seen = 0
        for (k in 0 until lagWindow) {
            val idx = endExclusive - 1 - k
            if (idx < 0) break
            val out = outcomes[idx]
            val off = k * 6
            vec[off + out.ordinal] = 1.0
            vec[off + 4] = if (out.isBlue) 1.0 else -1.0
            vec[off + 5] = if (out.ladderCount == 3) 1.0 else -1.0
            counts[out.ordinal]++
            seen++
            if (idx - 1 >= 0 && outcomes[idx - 1].isBlue != out.isBlue) altCount++
        }
        val base = lagWindow * 6
        val denom = seen.coerceAtLeast(1).toDouble()
        for (c in 0 until 4) vec[base + c] = (counts[c] / denom) - 0.25
        var streak = 0
        if (endExclusive > 0) {
            val last = outcomes[endExclusive - 1]
            streak = 1
            var p = endExclusive - 2
            while (p >= 0 && outcomes[p] == last && streak < 8) {
                streak++
                p--
            }
        }
        vec[base + 4] = streak / 8.0
        vec[base + 5] = (altCount / denom) - 0.5
        return vec
    }

    private fun clipAndScale(g: DoubleArray, scale: Double) {
        var normSq = 0.0
        for (i in g.indices) {
            val v = g[i] * scale
            g[i] = v
            normSq += v * v
        }
        val norm = sqrt(normSq)
        if (norm > gradClip && norm > 1e-9) {
            val f = gradClip / norm
            for (i in g.indices) g[i] *= f
        }
    }

    private fun adamUpdate(
        p: DoubleArray,
        g: DoubleArray,
        m: DoubleArray,
        v: DoubleArray,
        lr: Double,
        decay: Double
    ) {
        val b1c = 1.0 - Math.pow(0.9, adamStep.toDouble())
        val b2c = 1.0 - Math.pow(0.999, adamStep.toDouble())
        for (i in p.indices) {
            val gi = g[i] + decay * p[i]
            val mi = 0.9 * m[i] + 0.1 * gi
            val vi = 0.999 * v[i] + 0.001 * gi * gi
            m[i] = mi; v[i] = vi
            p[i] -= lr * (mi / b1c) / (sqrt(vi / b2c) + 1e-8)
        }
    }

    private fun softmax(logits: DoubleArray): DoubleArray {
        val mx = logits.maxOrNull() ?: 0.0
        val exps = DoubleArray(logits.size) { exp((logits[it] - mx).coerceIn(-20.0, 20.0)) }
        val sum = exps.sum().coerceAtLeast(1e-9)
        return DoubleArray(logits.size) { exps[it] / sum }
    }

    private fun saveToDisk() {
        val file = storageFile ?: return
        runCatching {
            val sb = StringBuilder()
            sb.append("version=1\n")
            sb.append("w1=").append(w1.joinToString(",")).append('\n')
            sb.append("b1=").append(b1.joinToString(",")).append('\n')
            sb.append("w2=").append(w2.joinToString(",")).append('\n')
            sb.append("b2=").append(b2.joinToString(",")).append('\n')
            sb.append("wo=").append(wo.joinToString(",")).append('\n')
            sb.append("bo=").append(bo.joinToString(",")).append('\n')
            sb.append("adamStep=").append(adamStep).append('\n')
            sb.append("epochs=").append(totalTrainedEpochs).append('\n')
            valAccTenths?.let { sb.append("valAcc=").append(it).append('\n') }
            valLogLoss?.let { sb.append("valLl=").append(it).append('\n') }
            val tmp = File(file.parentFile, "${file.name}.tmp")
            tmp.writeText(sb.toString())
            if (!tmp.renameTo(file)) {
                tmp.copyTo(file, overwrite = true)
                tmp.delete()
            }
        }
    }

    private fun loadFromDisk(): Boolean {
        val file = storageFile ?: return false
        if (!file.exists()) return false
        return runCatching {
            val map = mutableMapOf<String, String>()
            file.readLines().forEach { line ->
                val eq = line.indexOf('=')
                if (eq > 0) map[line.substring(0, eq)] = line.substring(eq + 1)
            }
            if (map["version"] != "1") return false
            fun parseArr(k: String, expected: Int): DoubleArray? {
                val parts = map[k]?.split(',') ?: return null
                if (parts.size != expected) return null
                return DoubleArray(expected) { parts[it].toDouble() }
            }
            w1 = parseArr("w1", w1.size) ?: return false
            b1 = parseArr("b1", b1.size) ?: return false
            w2 = parseArr("w2", w2.size) ?: return false
            b2 = parseArr("b2", b2.size) ?: return false
            wo = parseArr("wo", wo.size) ?: return false
            bo = parseArr("bo", bo.size) ?: return false
            adamStep = map["adamStep"]?.toIntOrNull() ?: 0
            totalTrainedEpochs = map["epochs"]?.toIntOrNull() ?: 0
            valAccTenths = map["valAcc"]?.toIntOrNull()
            valLogLoss = map["valLl"]?.toFloatOrNull()
            true
        }.getOrDefault(false)
    }
}

/**
 * 异构模型家族 #3：多滞后拉普拉斯平滑朴素贝叶斯分类器（Lag-1..12 Naive Bayes）。
 * 与神经网络完全互补：零随机初始化、解析闭式统计、极抗小样本过拟合。
 */
class MultiLagNaiveBayesBrain(
    private val maxLag: Int = 12,
    val displayName: String = "贝叶斯"
) {
    val parameterCount: Int
        get() = maxLag * 4 * 4 + 4

    @Volatile private var lastValAccTenths: Int? = null
    @Volatile private var lastValLogLoss: Float? = null

    fun getStats(): Triple<Int, Int?, Float?> = Triple(1, lastValAccTenths, lastValLogLoss)

    fun reset() {
        lastValAccTenths = null
        lastValLogLoss = null
    }

    fun evaluateValidation(recordsChronological: List<LadderRecord>): Pair<List<DoubleArray>, IntArray> {
        val valid = recordsChronological
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .mapNotNull { it.outcome }
        if (valid.size < 16) return emptyList<DoubleArray>() to IntArray(0)
        val totalSamples = valid.size - 1
        val valCount = min(60, max(3, (totalSamples * 0.2).toInt()))
        val start = totalSamples - valCount
        val preds = ArrayList<DoubleArray>(valCount)
        val targets = IntArray(valCount)
        var hits = 0
        var llSum = 0.0
        for (i in 0 until valCount) {
            val end = start + i + 1
            val p = predictSlice(valid, end)
            preds.add(p)
            val t = valid[end].ordinal
            targets[i] = t
            var best = 0
            for (c in 1 until 4) if (p[c] > p[best]) best = c
            if (best == t) hits++
            llSum += -ln(p[t].coerceIn(1e-7, 1.0))
        }
        lastValAccTenths = ((hits.toDouble() / valCount) * 1000.0).toInt().coerceIn(0, 1000)
        lastValLogLoss = (llSum / valCount).toFloat()
        return preds to targets
    }

    fun predictRawDistribution(recordsChronological: List<LadderRecord>): DoubleArray {
        val valid = recordsChronological
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .mapNotNull { it.outcome }
        if (valid.isEmpty()) return DoubleArray(4) { 0.25 }
        return predictSlice(valid, valid.size)
    }

    private fun predictSlice(outcomes: List<LadderOutcome>, endExclusive: Int): DoubleArray {
        val classCounts = DoubleArray(4) { 1.5 }
        for (i in 0 until endExclusive) classCounts[outcomes[i].ordinal] += 1.0
        val totalC = classCounts.sum()
        val logPost = DoubleArray(4) { ln(classCounts[it] / totalC) }

        val effectiveMaxLag = min(maxLag, endExclusive - 1)
        for (lag in 1..effectiveMaxLag) {
            val querySym = outcomes[endExclusive - lag].ordinal
            val matchCounts = DoubleArray(4) { 1.0 }
            val classTotals = DoubleArray(4) { 4.0 }
            for (i in lag until endExclusive) {
                val c = outcomes[i].ordinal
                classTotals[c] += 1.0
                if (outcomes[i - lag].ordinal == querySym) {
                    matchCounts[c] += 1.0
                }
            }
            val lagWeight = 1.0 / sqrt(lag.toDouble())
            for (c in 0 until 4) {
                logPost[c] += lagWeight * ln(matchCounts[c] / classTotals[c])
            }
        }

        val maxLp = logPost.maxOrNull() ?: 0.0
        val exps = DoubleArray(4) { exp((logPost[it] - maxLp).coerceIn(-20.0, 20.0)) }
        val sum = exps.sum().coerceAtLeast(1e-9)
        return DoubleArray(4) { exps[it] / sum }
    }
}
