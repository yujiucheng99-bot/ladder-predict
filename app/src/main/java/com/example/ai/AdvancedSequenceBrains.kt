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
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

private fun softmax4(logits: DoubleArray): DoubleArray {
    val mx = logits.maxOrNull() ?: 0.0
    val exps = DoubleArray(4) { exp((logits[it] - mx).coerceIn(-20.0, 20.0)) }
    val sum = exps.sum().coerceAtLeast(1e-9)
    return DoubleArray(4) { exps[it] / sum }
}

private fun sigmoid(x: Double): Double {
    val c = x.coerceIn(-20.0, 20.0)
    return 1.0 / (1.0 + exp(-c))
}

private fun tokenFeatures(out: LadderOutcome): DoubleArray {
    val v = DoubleArray(6)
    v[out.ordinal] = 1.0
    v[4] = if (out.isBlue) 1.0 else -1.0
    v[5] = if (out.ladderCount == 3) 1.0 else -1.0
    return v
}

/**
 * 异构模型家族 #4：多尺度膨胀门控因果卷积网络（Multi-Scale Dilated Gated TCN + Adam）。
 * 4 条并行膨胀分支（dilation = 1, 2, 4, 8，kernel = 4）同时捕获短/中/长周期局部模式，
 * 采用门控线性单元（GLU）抑制无关滞后噪声，并接残差前馈头输出 4 项概率。
 */
class DilatedTcnBrain(
    private val storageFile: File? = null,
    seed: Long = 20261301L,
    private val channels: Int = 32,
    private val ffnDim: Int = 48,
    private val l2Decay: Double = 0.0014,
    val displayName: String = "膨胀TCN"
) {
    val dilations = intArrayOf(1, 2, 4, 8)
    private val kernel = 4
    private val tokenDim = 6
    private val branchInDim = kernel * tokenDim // 24
    private val numBranches = dilations.size // 4
    private val outputDim = 4
    private val gradClip = 2.0

    // 4 parallel gated dilated branches: value & gate
    private var wVal = DoubleArray(numBranches * channels * branchInDim)
    private var bVal = DoubleArray(numBranches * channels)
    private var wGate = DoubleArray(numBranches * channels * branchInDim)
    private var bGate = DoubleArray(numBranches * channels)
    // Residual FFN: channels -> ffnDim -> outputDim
    private var wF1 = DoubleArray(ffnDim * channels)
    private var bF1 = DoubleArray(ffnDim)
    private var wOut = DoubleArray(outputDim * ffnDim)
    private var bOut = DoubleArray(outputDim)

    // Adam state
    private var mwVal = DoubleArray(wVal.size); private var vwVal = DoubleArray(wVal.size)
    private var mbVal = DoubleArray(bVal.size); private var vbVal = DoubleArray(bVal.size)
    private var mwGate = DoubleArray(wGate.size); private var vwGate = DoubleArray(wGate.size)
    private var mbGate = DoubleArray(bGate.size); private var vbGate = DoubleArray(bGate.size)
    private var mwF1 = DoubleArray(wF1.size); private var vwF1 = DoubleArray(wF1.size)
    private var mbF1 = DoubleArray(bF1.size); private var vbF1 = DoubleArray(bF1.size)
    private var mwOut = DoubleArray(wOut.size); private var vwOut = DoubleArray(wOut.size)
    private var mbOut = DoubleArray(bOut.size); private var vbOut = DoubleArray(bOut.size)
    private var adamStep = 0

    private var totalTrainedEpochs = 0
    private var valAccTenths: Int? = null
    private var valLogLoss: Float? = null
    private val rng = Random(seed)

    val parameterCount: Int
        get() = wVal.size + bVal.size + wGate.size + bGate.size + wF1.size + bF1.size + wOut.size + bOut.size

    init {
        if (!loadFromDisk()) initializeWeights()
    }

    @Synchronized
    private fun initializeWeights() {
        fillXavier(wVal, branchInDim); bVal.fill(0.0)
        fillXavier(wGate, branchInDim); bGate.fill(0.0)
        fillHe(wF1, channels); bF1.fill(0.0)
        fillXavier(wOut, ffnDim); bOut.fill(0.0)
        mwVal.fill(0.0); vwVal.fill(0.0); mbVal.fill(0.0); vbVal.fill(0.0)
        mwGate.fill(0.0); vwGate.fill(0.0); mbGate.fill(0.0); vbGate.fill(0.0)
        mwF1.fill(0.0); vwF1.fill(0.0); mbF1.fill(0.0); vbF1.fill(0.0)
        mwOut.fill(0.0); vwOut.fill(0.0); mbOut.fill(0.0); vbOut.fill(0.0)
        adamStep = 0
    }

    private fun fillXavier(arr: DoubleArray, fanIn: Int) {
        val s = sqrt(1.0 / fanIn.coerceAtLeast(1))
        for (i in arr.indices) arr[i] = (rng.nextGaussian() * s).coerceIn(-s * 2.5, s * 2.5)
    }

    private fun fillHe(arr: DoubleArray, fanIn: Int) {
        val s = sqrt(2.0 / fanIn.coerceAtLeast(1))
        for (i in arr.indices) arr[i] = (rng.nextGaussian() * s).coerceIn(-s * 2.5, s * 2.5)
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

        val tokens = Array(valid.size) { tokenFeatures(valid[it]) }
        val totalSamples = valid.size - 1
        val valCount = if (totalSamples >= 15) min(60, max(3, (totalSamples * 0.2).toInt())) else 0
        val trainEnd = totalSamples - valCount

        val branchInputs = Array(totalSamples) { s -> buildBranchInputs(tokens, s + 1) }
        val yAll = IntArray(totalSamples) { valid[it + 1].ordinal }

        val gwVal = DoubleArray(wVal.size); val gbVal = DoubleArray(bVal.size)
        val gwGate = DoubleArray(wGate.size); val gbGate = DoubleArray(bGate.size)
        val gwF1 = DoubleArray(wF1.size); val gbF1 = DoubleArray(bF1.size)
        val gwOut = DoubleArray(wOut.size); val gbOut = DoubleArray(bOut.size)

        val effEpochs = epochs.coerceIn(1, 200)
        val batchSize = 32
        var lastLoss = 1.3863

        for (ep in 1..effEpochs) {
            val lrDecay = 0.5 * (1.0 + cos(PI * (ep - 1).toDouble() / effEpochs.toDouble()))
            val lr = baseLr * (0.2 + 0.8 * lrDecay)
            var epLoss = 0.0
            var epCount = 0

            var start = 0
            while (start < trainEnd) {
                val end = min(trainEnd, start + batchSize)
                gwVal.fill(0.0); gbVal.fill(0.0)
                gwGate.fill(0.0); gbGate.fill(0.0)
                gwF1.fill(0.0); gbF1.fill(0.0)
                gwOut.fill(0.0); gbOut.fill(0.0)

                for (idx in start until end) {
                    val bIn = branchInputs[idx]
                    val target = yAll[idx]

                    val uAct = Array(numBranches) { DoubleArray(channels) }
                    val gAct = Array(numBranches) { DoubleArray(channels) }
                    val pooled = DoubleArray(channels)
                    val invB = 1.0 / numBranches

                    for (b in 0 until numBranches) {
                        val inp = bIn[b]
                        val bOffW = b * channels * branchInDim
                        val bOffB = b * channels
                        for (c in 0 until channels) {
                            val wOff = bOffW + c * branchInDim
                            var sv = bVal[bOffB + c]
                            var sg = bGate[bOffB + c]
                            for (j in 0 until branchInDim) {
                                sv += wVal[wOff + j] * inp[j]
                                sg += wGate[wOff + j] * inp[j]
                            }
                            val tv = tanh(sv.coerceIn(-12.0, 12.0))
                            val sgv = sigmoid(sg)
                            uAct[b][c] = tv
                            gAct[b][c] = sgv
                            pooled[c] += (tv * sgv) * invB
                        }
                    }

                    val fPre = DoubleArray(ffnDim)
                    val fAct = DoubleArray(ffnDim)
                    for (i in 0 until ffnDim) {
                        var s = bF1[i]
                        val off = i * channels
                        for (c in 0 until channels) s += wF1[off + c] * pooled[c]
                        fPre[i] = s
                        fAct[i] = if (s > 0.0) s else 0.05 * s
                    }

                    val logits = DoubleArray(outputDim)
                    for (o in 0 until outputDim) {
                        var s = bOut[o]
                        val off = o * ffnDim
                        for (i in 0 until ffnDim) s += wOut[off + i] * fAct[i]
                        logits[o] = s
                    }
                    val probs = softmax4(logits)
                    epLoss += -ln(probs[target].coerceIn(1e-7, 1.0))
                    epCount++

                    // Backprop
                    val dF = DoubleArray(ffnDim)
                    for (o in 0 until outputDim) {
                        val dl = probs[o] - if (o == target) 1.0 else 0.0
                        gbOut[o] += dl
                        val off = o * ffnDim
                        for (i in 0 until ffnDim) {
                            gwOut[off + i] += dl * fAct[i]
                            dF[i] += wOut[off + i] * dl
                        }
                    }

                    val dPool = DoubleArray(channels)
                    for (i in 0 until ffnDim) {
                        val dPre = dF[i] * if (fPre[i] > 0.0) 1.0 else 0.05
                        gbF1[i] += dPre
                        val off = i * channels
                        for (c in 0 until channels) {
                            gwF1[off + c] += dPre * pooled[c]
                            dPool[c] += wF1[off + c] * dPre
                        }
                    }

                    for (b in 0 until numBranches) {
                        val inp = bIn[b]
                        val bOffW = b * channels * branchInDim
                        val bOffB = b * channels
                        for (c in 0 until channels) {
                            val dBranch = dPool[c] * invB
                            val tv = uAct[b][c]
                            val sgv = gAct[b][c]
                            val dV = dBranch * sgv * (1.0 - tv * tv)
                            val dG = dBranch * tv * sgv * (1.0 - sgv)
                            gbVal[bOffB + c] += dV
                            gbGate[bOffB + c] += dG
                            val wOff = bOffW + c * branchInDim
                            for (j in 0 until branchInDim) {
                                val xj = inp[j]
                                gwVal[wOff + j] += dV * xj
                                gwGate[wOff + j] += dG * xj
                            }
                        }
                    }
                }

                val invBatch = 1.0 / (end - start).coerceAtLeast(1)
                clipScale(gwVal, invBatch); clipScale(gbVal, invBatch)
                clipScale(gwGate, invBatch); clipScale(gbGate, invBatch)
                clipScale(gwF1, invBatch); clipScale(gbF1, invBatch)
                clipScale(gwOut, invBatch); clipScale(gbOut, invBatch)

                adamStep++
                adamStepUpdate(wVal, gwVal, mwVal, vwVal, lr, l2Decay)
                adamStepUpdate(bVal, gbVal, mbVal, vbVal, lr, 0.0)
                adamStepUpdate(wGate, gwGate, mwGate, vwGate, lr, l2Decay)
                adamStepUpdate(bGate, gbGate, mbGate, vbGate, lr, 0.0)
                adamStepUpdate(wF1, gwF1, mwF1, vwF1, lr, l2Decay)
                adamStepUpdate(bF1, gbF1, mbF1, vbF1, lr, 0.0)
                adamStepUpdate(wOut, gwOut, mwOut, vwOut, lr, l2Decay)
                adamStepUpdate(bOut, gbOut, mbOut, vbOut, lr, 0.0)

                start += batchSize
            }

            lastLoss = if (epCount > 0) epLoss / epCount else 1.3863
            totalTrainedEpochs++
            onProgress?.invoke(ep, effEpochs, lastLoss.toFloat())
        }

        if (valCount > 0) {
            var hits = 0
            var llSum = 0.0
            for (idx in trainEnd until totalSamples) {
                val p = forwardBranches(branchInputs[idx])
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
        if (valid.isEmpty()) return DoubleArray(4) { 0.25 }
        val tokens = Array(valid.size) { tokenFeatures(valid[it]) }
        return forwardBranches(buildBranchInputs(tokens, valid.size))
    }

    @Synchronized
    fun getValidationPredictions(recordsChronological: List<LadderRecord>): Pair<List<DoubleArray>, IntArray> {
        val valid = recordsChronological
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .mapNotNull { it.outcome }
        if (valid.size < 16) return emptyList<DoubleArray>() to IntArray(0)
        val tokens = Array(valid.size) { tokenFeatures(valid[it]) }
        val totalSamples = valid.size - 1
        val valCount = min(60, max(3, (totalSamples * 0.2).toInt()))
        val start = totalSamples - valCount
        val preds = ArrayList<DoubleArray>(valCount)
        val targets = IntArray(valCount)
        for (i in 0 until valCount) {
            preds.add(forwardBranches(buildBranchInputs(tokens, start + i + 1)))
            targets[i] = valid[start + i + 1].ordinal
        }
        return preds to targets
    }

    private fun buildBranchInputs(tokens: Array<DoubleArray>, endExclusive: Int): Array<DoubleArray> {
        return Array(numBranches) { b ->
            val d = dilations[b]
            val vec = DoubleArray(branchInDim)
            for (k in 0 until kernel) {
                val idx = endExclusive - 1 - k * d
                if (idx >= 0) {
                    System.arraycopy(tokens[idx], 0, vec, k * tokenDim, tokenDim)
                }
            }
            vec
        }
    }

    private fun forwardBranches(bIn: Array<DoubleArray>): DoubleArray {
        val pooled = DoubleArray(channels)
        val invB = 1.0 / numBranches
        for (b in 0 until numBranches) {
            val inp = bIn[b]
            val bOffW = b * channels * branchInDim
            val bOffB = b * channels
            for (c in 0 until channels) {
                val wOff = bOffW + c * branchInDim
                var sv = bVal[bOffB + c]
                var sg = bGate[bOffB + c]
                for (j in 0 until branchInDim) {
                    sv += wVal[wOff + j] * inp[j]
                    sg += wGate[wOff + j] * inp[j]
                }
                pooled[c] += tanh(sv.coerceIn(-12.0, 12.0)) * sigmoid(sg) * invB
            }
        }
        val fAct = DoubleArray(ffnDim)
        for (i in 0 until ffnDim) {
            var s = bF1[i]
            val off = i * channels
            for (c in 0 until channels) s += wF1[off + c] * pooled[c]
            fAct[i] = if (s > 0.0) s else 0.05 * s
        }
        val logits = DoubleArray(outputDim)
        for (o in 0 until outputDim) {
            var s = bOut[o]
            val off = o * ffnDim
            for (i in 0 until ffnDim) s += wOut[off + i] * fAct[i]
            logits[o] = s
        }
        return softmax4(logits)
    }

    private fun clipScale(g: DoubleArray, scale: Double) {
        var sq = 0.0
        for (i in g.indices) {
            val v = g[i] * scale
            g[i] = v
            sq += v * v
        }
        val norm = sqrt(sq)
        if (norm > gradClip && norm > 1e-9) {
            val f = gradClip / norm
            for (i in g.indices) g[i] *= f
        }
    }

    private fun adamStepUpdate(p: DoubleArray, g: DoubleArray, m: DoubleArray, v: DoubleArray, lr: Double, decay: Double) {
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

    private fun saveToDisk() {
        val file = storageFile ?: return
        runCatching {
            val sb = StringBuilder()
            sb.append("version=1\n")
            sb.append("wVal=").append(wVal.joinToString(",")).append('\n')
            sb.append("bVal=").append(bVal.joinToString(",")).append('\n')
            sb.append("wGate=").append(wGate.joinToString(",")).append('\n')
            sb.append("bGate=").append(bGate.joinToString(",")).append('\n')
            sb.append("wF1=").append(wF1.joinToString(",")).append('\n')
            sb.append("bF1=").append(bF1.joinToString(",")).append('\n')
            sb.append("wOut=").append(wOut.joinToString(",")).append('\n')
            sb.append("bOut=").append(bOut.joinToString(",")).append('\n')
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
            fun arr(k: String, n: Int): DoubleArray? {
                val p = map[k]?.split(',') ?: return null
                if (p.size != n) return null
                return DoubleArray(n) { p[it].toDouble() }
            }
            wVal = arr("wVal", wVal.size) ?: return false
            bVal = arr("bVal", bVal.size) ?: return false
            wGate = arr("wGate", wGate.size) ?: return false
            bGate = arr("bGate", bGate.size) ?: return false
            wF1 = arr("wF1", wF1.size) ?: return false
            bF1 = arr("bF1", bF1.size) ?: return false
            wOut = arr("wOut", wOut.size) ?: return false
            bOut = arr("bOut", bOut.size) ?: return false
            adamStep = map["adamStep"]?.toIntOrNull() ?: 0
            totalTrainedEpochs = map["epochs"]?.toIntOrNull() ?: 0
            valAccTenths = map["valAcc"]?.toIntOrNull()
            valLogLoss = map["valLl"]?.toFloatOrNull()
            true
        }.getOrDefault(false)
    }
}

/**
 * 异构模型家族 #5：因果检索注意力网络（Tiny Causal Cross-Time Attention / Induction Head）。
 * 将最近 2 期作为 Query，在过去 24 期历史 Key 中执行缩放点积注意力检索，
 * Value 中编码对应历史时刻「下一期真实开奖结果」，学习可微分的相似形态匹配机制。
 */
class TinyAttentionBrain(
    private val storageFile: File? = null,
    seed: Long = 20261302L,
    val window: Int = 24,
    private val dModel: Int = 32,
    private val ffnDim: Int = 48,
    private val l2Decay: Double = 0.0012,
    val displayName: String = "注意力"
) {
    private val queryDim = 12 // x[t-1] (6) + x[t-2] (6)
    private val keyDim = 10   // x[p] (6) + pos (4)
    private val valDim = 14   // x[p] (6) + pos (4) + nextOneHot[p+1] (4)
    private val headInDim = dModel + queryDim // 44
    private val outputDim = 4
    private val gradClip = 2.0
    private val invSqrtD = 1.0 / sqrt(dModel.toDouble())

    private var wQ = DoubleArray(dModel * queryDim)
    private var wK = DoubleArray(dModel * keyDim)
    private var wV = DoubleArray(dModel * valDim)
    private var wF1 = DoubleArray(ffnDim * headInDim)
    private var bF1 = DoubleArray(ffnDim)
    private var wOut = DoubleArray(outputDim * ffnDim)
    private var bOut = DoubleArray(outputDim)

    private var mwQ = DoubleArray(wQ.size); private var vwQ = DoubleArray(wQ.size)
    private var mwK = DoubleArray(wK.size); private var vwK = DoubleArray(wK.size)
    private var mwV = DoubleArray(wV.size); private var vwV = DoubleArray(wV.size)
    private var mwF1 = DoubleArray(wF1.size); private var vwF1 = DoubleArray(wF1.size)
    private var mbF1 = DoubleArray(bF1.size); private var vbF1 = DoubleArray(bF1.size)
    private var mwOut = DoubleArray(wOut.size); private var vwOut = DoubleArray(wOut.size)
    private var mbOut = DoubleArray(bOut.size); private var vbOut = DoubleArray(bOut.size)
    private var adamStep = 0

    private var totalTrainedEpochs = 0
    private var valAccTenths: Int? = null
    private var valLogLoss: Float? = null
    private val rng = Random(seed)

    val parameterCount: Int
        get() = wQ.size + wK.size + wV.size + wF1.size + bF1.size + wOut.size + bOut.size

    init {
        if (!loadFromDisk()) initializeWeights()
    }

    @Synchronized
    private fun initializeWeights() {
        fillXavier(wQ, queryDim)
        fillXavier(wK, keyDim)
        fillXavier(wV, valDim)
        fillHe(wF1, headInDim); bF1.fill(0.0)
        fillXavier(wOut, ffnDim); bOut.fill(0.0)
        mwQ.fill(0.0); vwQ.fill(0.0)
        mwK.fill(0.0); vwK.fill(0.0)
        mwV.fill(0.0); vwV.fill(0.0)
        mwF1.fill(0.0); vwF1.fill(0.0); mbF1.fill(0.0); vbF1.fill(0.0)
        mwOut.fill(0.0); vwOut.fill(0.0); mbOut.fill(0.0); vbOut.fill(0.0)
        adamStep = 0
    }

    private fun fillXavier(arr: DoubleArray, fanIn: Int) {
        val s = sqrt(1.0 / fanIn.coerceAtLeast(1))
        for (i in arr.indices) arr[i] = (rng.nextGaussian() * s).coerceIn(-s * 2.5, s * 2.5)
    }

    private fun fillHe(arr: DoubleArray, fanIn: Int) {
        val s = sqrt(2.0 / fanIn.coerceAtLeast(1))
        for (i in arr.indices) arr[i] = (rng.nextGaussian() * s).coerceIn(-s * 2.5, s * 2.5)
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
        if (valid.size < 5) return 1.3863f

        val tokens = Array(valid.size) { tokenFeatures(valid[it]) }
        val totalSamples = valid.size - 1
        val valCount = if (totalSamples >= 15) min(60, max(3, (totalSamples * 0.2).toInt())) else 0
        val trainEnd = totalSamples - valCount

        val gwQ = DoubleArray(wQ.size)
        val gwK = DoubleArray(wK.size)
        val gwV = DoubleArray(wV.size)
        val gwF1 = DoubleArray(wF1.size); val gbF1 = DoubleArray(bF1.size)
        val gwOut = DoubleArray(wOut.size); val gbOut = DoubleArray(bOut.size)

        val effEpochs = epochs.coerceIn(1, 200)
        val batchSize = 32
        var lastLoss = 1.3863

        for (ep in 1..effEpochs) {
            val lrDecay = 0.5 * (1.0 + cos(PI * (ep - 1).toDouble() / effEpochs.toDouble()))
            val lr = baseLr * (0.2 + 0.8 * lrDecay)
            var epLoss = 0.0
            var epCount = 0

            var start = 0
            while (start < trainEnd) {
                val end = min(trainEnd, start + batchSize)
                gwQ.fill(0.0); gwK.fill(0.0); gwV.fill(0.0)
                gwF1.fill(0.0); gbF1.fill(0.0)
                gwOut.fill(0.0); gbOut.fill(0.0)

                for (s in start until end) {
                    val endEx = s + 1
                    val target = valid[endEx].ordinal
                    val qIn = buildQueryVec(tokens, endEx)
                    val memStart = max(0, endEx - 1 - window)
                    val memEnd = endEx - 1 // strictly past: p+1 < endEx
                    val memLen = (memEnd - memStart).coerceAtLeast(0)

                    val q = DoubleArray(dModel)
                    for (d in 0 until dModel) {
                        var sum = 0.0
                        val off = d * queryDim
                        for (j in 0 until queryDim) sum += wQ[off + j] * qIn[j]
                        q[d] = sum
                    }

                    val kVecs = Array(memLen) { DoubleArray(keyDim) }
                    val vVecs = Array(memLen) { DoubleArray(valDim) }
                    val ks = Array(memLen) { DoubleArray(dModel) }
                    val vs = Array(memLen) { DoubleArray(dModel) }
                    val scores = DoubleArray(memLen)

                    for (m in 0 until memLen) {
                        val p = memStart + m
                        val age = (endEx - 1 - p).toDouble() / window.toDouble()
                        val kv = kVecs[m]
                        val vv = vVecs[m]
                        System.arraycopy(tokens[p], 0, kv, 0, 6)
                        kv[6] = sin(age * PI); kv[7] = cos(age * PI)
                        kv[8] = sin(age * 2.0 * PI); kv[9] = cos(age * 2.0 * PI)
                        System.arraycopy(kv, 0, vv, 0, 10)
                        vv[10 + valid[p + 1].ordinal] = 1.0

                        var dot = 0.0
                        for (d in 0 until dModel) {
                            var sk = 0.0
                            val ok = d * keyDim
                            for (j in 0 until keyDim) sk += wK[ok + j] * kv[j]
                            ks[m][d] = sk

                            var sv = 0.0
                            val ov = d * valDim
                            for (j in 0 until valDim) sv += wV[ov + j] * vv[j]
                            vs[m][d] = sv
                            dot += q[d] * sk
                        }
                        scores[m] = dot * invSqrtD
                    }

                    val attn = if (memLen > 0) {
                        val mx = scores.maxOrNull() ?: 0.0
                        val ex = DoubleArray(memLen) { exp((scores[it] - mx).coerceIn(-20.0, 20.0)) }
                        val sm = ex.sum().coerceAtLeast(1e-9)
                        DoubleArray(memLen) { ex[it] / sm }
                    } else {
                        DoubleArray(0)
                    }

                    val headIn = DoubleArray(headInDim)
                    for (m in 0 until memLen) {
                        val a = attn[m]
                        for (d in 0 until dModel) headIn[d] += a * vs[m][d]
                    }
                    System.arraycopy(qIn, 0, headIn, dModel, queryDim)

                    val fPre = DoubleArray(ffnDim)
                    val fAct = DoubleArray(ffnDim)
                    for (i in 0 until ffnDim) {
                        var sum = bF1[i]
                        val off = i * headInDim
                        for (j in 0 until headInDim) sum += wF1[off + j] * headIn[j]
                        fPre[i] = sum
                        fAct[i] = if (sum > 0.0) sum else 0.05 * sum
                    }

                    val logits = DoubleArray(outputDim)
                    for (o in 0 until outputDim) {
                        var sum = bOut[o]
                        val off = o * ffnDim
                        for (i in 0 until ffnDim) sum += wOut[off + i] * fAct[i]
                        logits[o] = sum
                    }
                    val probs = softmax4(logits)
                    epLoss += -ln(probs[target].coerceIn(1e-7, 1.0))
                    epCount++

                    // Backprop
                    val dF = DoubleArray(ffnDim)
                    for (o in 0 until outputDim) {
                        val dl = probs[o] - if (o == target) 1.0 else 0.0
                        gbOut[o] += dl
                        val off = o * ffnDim
                        for (i in 0 until ffnDim) {
                            gwOut[off + i] += dl * fAct[i]
                            dF[i] += wOut[off + i] * dl
                        }
                    }

                    val dCtx = DoubleArray(dModel)
                    for (i in 0 until ffnDim) {
                        val dPre = dF[i] * if (fPre[i] > 0.0) 1.0 else 0.05
                        gbF1[i] += dPre
                        val off = i * headInDim
                        for (j in 0 until headInDim) {
                            gwF1[off + j] += dPre * headIn[j]
                            if (j < dModel) dCtx[j] += wF1[off + j] * dPre
                        }
                    }

                    if (memLen > 0) {
                        val dAttn = DoubleArray(memLen)
                        for (m in 0 until memLen) {
                            val a = attn[m]
                            var da = 0.0
                            for (d in 0 until dModel) {
                                da += dCtx[d] * vs[m][d]
                                val dv = a * dCtx[d]
                                val ov = d * valDim
                                for (j in 0 until valDim) gwV[ov + j] += dv * vVecs[m][j]
                            }
                            dAttn[m] = da
                        }

                        var dotDA = 0.0
                        for (m in 0 until memLen) dotDA += attn[m] * dAttn[m]
                        val dQ = DoubleArray(dModel)
                        for (m in 0 until memLen) {
                            val dScore = attn[m] * (dAttn[m] - dotDA) * invSqrtD
                            for (d in 0 until dModel) {
                                dQ[d] += dScore * ks[m][d]
                                val dk = dScore * q[d]
                                val ok = d * keyDim
                                for (j in 0 until keyDim) gwK[ok + j] += dk * kVecs[m][j]
                            }
                        }
                        for (d in 0 until dModel) {
                            val oq = d * queryDim
                            for (j in 0 until queryDim) gwQ[oq + j] += dQ[d] * qIn[j]
                        }
                    }
                }

                val invB = 1.0 / (end - start).coerceAtLeast(1)
                clipScale(gwQ, invB); clipScale(gwK, invB); clipScale(gwV, invB)
                clipScale(gwF1, invB); clipScale(gbF1, invB)
                clipScale(gwOut, invB); clipScale(gbOut, invB)

                adamStep++
                adamStepUpdate(wQ, gwQ, mwQ, vwQ, lr, l2Decay)
                adamStepUpdate(wK, gwK, mwK, vwK, lr, l2Decay)
                adamStepUpdate(wV, gwV, mwV, vwV, lr, l2Decay)
                adamStepUpdate(wF1, gwF1, mwF1, vwF1, lr, l2Decay)
                adamStepUpdate(bF1, gbF1, mbF1, vbF1, lr, 0.0)
                adamStepUpdate(wOut, gwOut, mwOut, vwOut, lr, l2Decay)
                adamStepUpdate(bOut, gbOut, mbOut, vbOut, lr, 0.0)

                start += batchSize
            }

            lastLoss = if (epCount > 0) epLoss / epCount else 1.3863
            totalTrainedEpochs++
            onProgress?.invoke(ep, effEpochs, lastLoss.toFloat())
        }

        if (valCount > 0) {
            var hits = 0
            var llSum = 0.0
            for (s in trainEnd until totalSamples) {
                val p = forwardAt(valid, tokens, s + 1)
                var best = 0
                for (c in 1 until 4) if (p[c] > p[best]) best = c
                if (best == valid[s + 1].ordinal) hits++
                llSum += -ln(p[valid[s + 1].ordinal].coerceIn(1e-7, 1.0))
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
        if (valid.size < 2) return DoubleArray(4) { 0.25 }
        val tokens = Array(valid.size) { tokenFeatures(valid[it]) }
        return forwardAt(valid, tokens, valid.size)
    }

    @Synchronized
    fun getValidationPredictions(recordsChronological: List<LadderRecord>): Pair<List<DoubleArray>, IntArray> {
        val valid = recordsChronological
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .mapNotNull { it.outcome }
        if (valid.size < 16) return emptyList<DoubleArray>() to IntArray(0)
        val tokens = Array(valid.size) { tokenFeatures(valid[it]) }
        val totalSamples = valid.size - 1
        val valCount = min(60, max(3, (totalSamples * 0.2).toInt()))
        val start = totalSamples - valCount
        val preds = ArrayList<DoubleArray>(valCount)
        val targets = IntArray(valCount)
        for (i in 0 until valCount) {
            preds.add(forwardAt(valid, tokens, start + i + 1))
            targets[i] = valid[start + i + 1].ordinal
        }
        return preds to targets
    }

    private fun buildQueryVec(tokens: Array<DoubleArray>, endEx: Int): DoubleArray {
        val q = DoubleArray(queryDim)
        if (endEx - 1 >= 0) System.arraycopy(tokens[endEx - 1], 0, q, 0, 6)
        if (endEx - 2 >= 0) System.arraycopy(tokens[endEx - 2], 0, q, 6, 6)
        return q
    }

    private fun forwardAt(valid: List<LadderOutcome>, tokens: Array<DoubleArray>, endEx: Int): DoubleArray {
        val qIn = buildQueryVec(tokens, endEx)
        val memStart = max(0, endEx - 1 - window)
        val memEnd = endEx - 1
        val memLen = (memEnd - memStart).coerceAtLeast(0)

        val q = DoubleArray(dModel)
        for (d in 0 until dModel) {
            var sum = 0.0
            val off = d * queryDim
            for (j in 0 until queryDim) sum += wQ[off + j] * qIn[j]
            q[d] = sum
        }

        val headIn = DoubleArray(headInDim)
        if (memLen > 0) {
            val scores = DoubleArray(memLen)
            val vs = Array(memLen) { DoubleArray(dModel) }
            val kv = DoubleArray(keyDim)
            val vv = DoubleArray(valDim)
            for (m in 0 until memLen) {
                val p = memStart + m
                val age = (endEx - 1 - p).toDouble() / window.toDouble()
                System.arraycopy(tokens[p], 0, kv, 0, 6)
                kv[6] = sin(age * PI); kv[7] = cos(age * PI)
                kv[8] = sin(age * 2.0 * PI); kv[9] = cos(age * 2.0 * PI)
                System.arraycopy(kv, 0, vv, 0, 10)
                vv[10] = 0.0; vv[11] = 0.0; vv[12] = 0.0; vv[13] = 0.0
                vv[10 + valid[p + 1].ordinal] = 1.0

                var dot = 0.0
                for (d in 0 until dModel) {
                    var sk = 0.0
                    val ok = d * keyDim
                    for (j in 0 until keyDim) sk += wK[ok + j] * kv[j]
                    var sv = 0.0
                    val ov = d * valDim
                    for (j in 0 until valDim) sv += wV[ov + j] * vv[j]
                    vs[m][d] = sv
                    dot += q[d] * sk
                }
                scores[m] = dot * invSqrtD
            }
            val mx = scores.maxOrNull() ?: 0.0
            val ex = DoubleArray(memLen) { exp((scores[it] - mx).coerceIn(-20.0, 20.0)) }
            val sm = ex.sum().coerceAtLeast(1e-9)
            for (m in 0 until memLen) {
                val a = ex[m] / sm
                for (d in 0 until dModel) headIn[d] += a * vs[m][d]
            }
        }
        System.arraycopy(qIn, 0, headIn, dModel, queryDim)

        val fAct = DoubleArray(ffnDim)
        for (i in 0 until ffnDim) {
            var sum = bF1[i]
            val off = i * headInDim
            for (j in 0 until headInDim) sum += wF1[off + j] * headIn[j]
            fAct[i] = if (sum > 0.0) sum else 0.05 * sum
        }
        val logits = DoubleArray(outputDim)
        for (o in 0 until outputDim) {
            var sum = bOut[o]
            val off = o * ffnDim
            for (i in 0 until ffnDim) sum += wOut[off + i] * fAct[i]
            logits[o] = sum
        }
        return softmax4(logits)
    }

    private fun clipScale(g: DoubleArray, scale: Double) {
        var sq = 0.0
        for (i in g.indices) {
            val v = g[i] * scale
            g[i] = v
            sq += v * v
        }
        val norm = sqrt(sq)
        if (norm > gradClip && norm > 1e-9) {
            val f = gradClip / norm
            for (i in g.indices) g[i] *= f
        }
    }

    private fun adamStepUpdate(p: DoubleArray, g: DoubleArray, m: DoubleArray, v: DoubleArray, lr: Double, decay: Double) {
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

    private fun saveToDisk() {
        val file = storageFile ?: return
        runCatching {
            val sb = StringBuilder()
            sb.append("version=1\n")
            sb.append("wQ=").append(wQ.joinToString(",")).append('\n')
            sb.append("wK=").append(wK.joinToString(",")).append('\n')
            sb.append("wV=").append(wV.joinToString(",")).append('\n')
            sb.append("wF1=").append(wF1.joinToString(",")).append('\n')
            sb.append("bF1=").append(bF1.joinToString(",")).append('\n')
            sb.append("wOut=").append(wOut.joinToString(",")).append('\n')
            sb.append("bOut=").append(bOut.joinToString(",")).append('\n')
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
            fun arr(k: String, n: Int): DoubleArray? {
                val p = map[k]?.split(',') ?: return null
                if (p.size != n) return null
                return DoubleArray(n) { p[it].toDouble() }
            }
            wQ = arr("wQ", wQ.size) ?: return false
            wK = arr("wK", wK.size) ?: return false
            wV = arr("wV", wV.size) ?: return false
            wF1 = arr("wF1", wF1.size) ?: return false
            bF1 = arr("bF1", bF1.size) ?: return false
            wOut = arr("wOut", wOut.size) ?: return false
            bOut = arr("bOut", bOut.size) ?: return false
            adamStep = map["adamStep"]?.toIntOrNull() ?: 0
            totalTrainedEpochs = map["epochs"]?.toIntOrNull() ?: 0
            valAccTenths = map["valAcc"]?.toIntOrNull()
            valLogLoss = map["valLl"]?.toFloatOrNull()
            true
        }.getOrDefault(false)
    }
}

/**
 * 异构模型家族 #6：多分类梯度提升决策树（Multi-Class GBDT Decision Stumps）。
 * 基于 24 维领域特征（连开长度、遗漏期数、多窗口偏态、交替率、周期重现），
 * 通过正则化二阶增益选择最佳切分规则，专长捕获神经网络易忽略的硬阈值规律。
 */
class GradientBoostedBrain(
    private val numRounds: Int = 20,
    private val learningRate: Double = 0.14,
    private val lambdaReg: Double = 6.0,
    val displayName: String = "提升树"
) {
    private data class Stump(val feature: Int, val threshold: Double, val leftVal: Double, val rightVal: Double)

    val parameterCount: Int = numRounds * 4 * 4 // 320 effective split parameters

    @Volatile private var trees: Array<List<Stump>> = Array(4) { emptyList() }
    @Volatile private var trainedFlag: Int = 0
    @Volatile private var valAccTenths: Int? = null
    @Volatile private var valLogLoss: Float? = null

    fun getStats(): Triple<Int, Int?, Float?> = Triple(trainedFlag, valAccTenths, valLogLoss)

    fun reset() {
        trees = Array(4) { emptyList() }
        trainedFlag = 0
        valAccTenths = null
        valLogLoss = null
    }

    @Synchronized
    fun train(recordsChronological: List<LadderRecord>) {
        val valid = recordsChronological
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .mapNotNull { it.outcome }
        if (valid.size < 10) return

        val totalSamples = valid.size - 1
        val valCount = if (totalSamples >= 15) min(60, max(3, (totalSamples * 0.2).toInt())) else 0
        val trainEnd = totalSamples - valCount

        val xAll = Array(totalSamples) { extractFeatures(valid, it + 1) }
        val yAll = IntArray(totalSamples) { valid[it + 1].ordinal }

        val scores = Array(trainEnd) { DoubleArray(4) }
        val built = Array(4) { mutableListOf<Stump>() }

        for (round in 0 until numRounds) {
            val probs = Array(trainEnd) { softmax4(scores[it]) }
            for (c in 0 until 4) {
                val g = DoubleArray(trainEnd) { probs[it][c] - if (yAll[it] == c) 1.0 else 0.0 }
                val h = DoubleArray(trainEnd) { (probs[it][c] * (1.0 - probs[it][c])).coerceAtLeast(1e-4) }
                val stump = fitBestStump(xAll, trainEnd, g, h)
                built[c].add(stump)
                for (i in 0 until trainEnd) {
                    val v = if (xAll[i][stump.feature] <= stump.threshold) stump.leftVal else stump.rightVal
                    scores[i][c] += learningRate * v
                }
            }
        }

        trees = Array(4) { built[it].toList() }
        trainedFlag = numRounds

        if (valCount > 0) {
            var hits = 0
            var llSum = 0.0
            for (i in trainEnd until totalSamples) {
                val p = predictFeatures(xAll[i])
                var best = 0
                for (c in 1 until 4) if (p[c] > p[best]) best = c
                if (best == yAll[i]) hits++
                llSum += -ln(p[yAll[i]].coerceIn(1e-7, 1.0))
            }
            valAccTenths = ((hits.toDouble() / valCount) * 1000.0).toInt().coerceIn(0, 1000)
            valLogLoss = (llSum / valCount).toFloat()
        }
    }

    fun predictRawDistribution(recordsChronological: List<LadderRecord>): DoubleArray {
        val valid = recordsChronological
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .mapNotNull { it.outcome }
        if (valid.isEmpty() || trainedFlag <= 0) return DoubleArray(4) { 0.25 }
        return predictFeatures(extractFeatures(valid, valid.size))
    }

    fun getValidationPredictions(recordsChronological: List<LadderRecord>): Pair<List<DoubleArray>, IntArray> {
        val valid = recordsChronological
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .mapNotNull { it.outcome }
        if (valid.size < 16 || trainedFlag <= 0) return emptyList<DoubleArray>() to IntArray(0)
        val totalSamples = valid.size - 1
        val valCount = min(60, max(3, (totalSamples * 0.2).toInt()))
        val start = totalSamples - valCount
        val preds = ArrayList<DoubleArray>(valCount)
        val targets = IntArray(valCount)
        for (i in 0 until valCount) {
            preds.add(predictFeatures(extractFeatures(valid, start + i + 1)))
            targets[i] = valid[start + i + 1].ordinal
        }
        return preds to targets
    }

    private fun predictFeatures(x: DoubleArray): DoubleArray {
        val logits = DoubleArray(4)
        for (c in 0 until 4) {
            var s = 0.0
            for (st in trees[c]) {
                s += learningRate * if (x[st.feature] <= st.threshold) st.leftVal else st.rightVal
            }
            logits[c] = s
        }
        return softmax4(logits)
    }

    private fun fitBestStump(xAll: Array<DoubleArray>, n: Int, g: DoubleArray, h: DoubleArray): Stump {
        val totalG = g.sum()
        val totalH = h.sum()
        val baseScore = (totalG * totalG) / (totalH + lambdaReg)
        val thresholds = doubleArrayOf(0.15, 0.35, 0.5, 0.65, 0.85)
        var bestGain = 0.0
        var bestStump = Stump(0, 0.5, -totalG / (totalH + lambdaReg), -totalG / (totalH + lambdaReg))

        val featCount = xAll[0].size
        for (f in 0 until featCount) {
            for (thr in thresholds) {
                var gl = 0.0; var hl = 0.0
                for (i in 0 until n) {
                    if (xAll[i][f] <= thr) {
                        gl += g[i]; hl += h[i]
                    }
                }
                val gr = totalG - gl
                val hr = totalH - hl
                if (hl < 1e-4 || hr < 1e-4) continue
                val gain = (gl * gl) / (hl + lambdaReg) + (gr * gr) / (hr + lambdaReg) - baseScore
                if (gain > bestGain) {
                    bestGain = gain
                    bestStump = Stump(
                        feature = f,
                        threshold = thr,
                        leftVal = (-gl / (hl + lambdaReg)).coerceIn(-2.0, 2.0),
                        rightVal = (-gr / (hr + lambdaReg)).coerceIn(-2.0, 2.0)
                    )
                }
            }
        }
        return bestStump
    }

    private fun extractFeatures(outcomes: List<LadderOutcome>, endEx: Int): DoubleArray {
        val f = DoubleArray(24)
        val last = outcomes[endEx - 1]
        f[last.ordinal] = 1.0
        if (endEx >= 2) f[4 + outcomes[endEx - 2].ordinal] = 1.0
        f[8] = if (last.isBlue) 1.0 else 0.0
        f[9] = if (last.ladderCount == 3) 1.0 else 0.0

        var cStreak = 1; var lStreak = 1; var eStreak = 1
        var p = endEx - 2
        while (p >= 0 && outcomes[p].isBlue == last.isBlue && cStreak < 10) { cStreak++; p-- }
        p = endEx - 2
        while (p >= 0 && outcomes[p].ladderCount == last.ladderCount && lStreak < 10) { lStreak++; p-- }
        p = endEx - 2
        while (p >= 0 && outcomes[p] == last && eStreak < 10) { eStreak++; p-- }
        f[10] = cStreak / 10.0; f[11] = lStreak / 10.0; f[12] = eStreak / 10.0

        val w10 = min(10, endEx)
        var b10 = 0; var t10 = 0
        for (i in endEx - w10 until endEx) {
            if (outcomes[i].isBlue) b10++
            if (outcomes[i].ladderCount == 3) t10++
        }
        f[13] = b10.toDouble() / w10; f[14] = t10.toDouble() / w10

        val w30 = min(30, endEx)
        var b30 = 0; var t30 = 0
        for (i in endEx - w30 until endEx) {
            if (outcomes[i].isBlue) b30++
            if (outcomes[i].ladderCount == 3) t30++
        }
        f[15] = b30.toDouble() / w30; f[16] = t30.toDouble() / w30

        val wAlt = min(12, endEx - 1)
        var alts = 0
        for (i in endEx - wAlt until endEx) {
            if (i - 1 >= 0 && outcomes[i].isBlue != outcomes[i - 1].isBlue) alts++
        }
        f[17] = if (wAlt > 0) alts.toDouble() / wAlt else 0.5

        for (c in 0 until 4) {
            var gap = 20
            for (d in 1..min(20, endEx)) {
                if (outcomes[endEx - d].ordinal == c) {
                    gap = d
                    break
                }
            }
            f[18 + c] = gap / 20.0
        }
        f[22] = if (endEx >= 2 && outcomes[endEx - 1] == outcomes[endEx - 2]) 1.0 else 0.0
        f[23] = if (endEx >= 3 && outcomes[endEx - 1] == outcomes[endEx - 3]) 1.0 else 0.0
        return f
    }
}

/**
 * 异构模型家族 #7：变阶上下文树预测器（Variable-Order PPM-C Context Tree，阶数 0..10）。
 * 经典信息论序列压缩最优估计器：从最高匹配上下文阶数自适应向低阶回退并平滑逃逸概率，
 * 零随机初始化、极抗小样本噪音，对真实循环/高阶马尔可夫规律具备极强捕获力。
 */
class ContextTreeBrain(
    private val maxOrder: Int = 10,
    val displayName: String = "上下文树"
) {
    val parameterCount: Int = 1024 // nominal suffix context capacity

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

    private fun predictSlice(outcomes: List<LadderOutcome>, endEx: Int): DoubleArray {
        // Order-0 Dirichlet base
        val counts0 = DoubleArray(4) { 1.0 }
        for (i in 0 until endEx) counts0[outcomes[i].ordinal] += 1.0
        val total0 = counts0.sum()
        var blended = DoubleArray(4) { counts0[it] / total0 }

        val effMax = min(maxOrder, endEx - 1)
        for (order in 1..effMax) {
            val counts = IntArray(4)
            var total = 0
            var unique = 0
            for (i in order until endEx) {
                var match = true
                for (k in 1..order) {
                    if (outcomes[i - k] != outcomes[endEx - k]) {
                        match = false
                        break
                    }
                }
                if (match) {
                    val o = outcomes[i].ordinal
                    if (counts[o] == 0) unique++
                    counts[o]++
                    total++
                }
            }
            if (total == 0) break // No longer context exists
            // PPM-C escape probability + sample-size confidence gate
            val esc = unique.toDouble() / (total + unique).toDouble()
            val conf = 1.0 - esc
            val next = DoubleArray(4) { c ->
                val pOrder = counts[c].toDouble() / (total + unique).toDouble()
                pOrder + esc * blended[c]
            }
            // Gently smooth higher orders when sample count is tiny
            val weight = (total.toDouble() / (total + 3.0)) * conf
            val invW = 1.0 - weight
            blended = DoubleArray(4) { c ->
                weight * next[c] + invW * blended[c]
            }
        }
        val s = blended.sum().coerceAtLeast(1e-9)
        return DoubleArray(4) { blended[it] / s }
    }
}
