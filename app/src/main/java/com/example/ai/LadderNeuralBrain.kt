package com.example.ai

import com.example.data.LadderOutcome
import com.example.data.LadderRecord
import com.example.domain.OutcomeProbability
import com.example.domain.PredictionEngine
import com.example.domain.PredictionResult
import java.io.File
import java.util.Calendar
import java.util.Random
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

data class NeuralBrainSnapshot(
    val level: Int,
    val levelTitle: String,
    val totalTrainedEpochs: Int,
    val trainedRecordCount: Int,
    val parameterCount: Int,
    val lastLoss: Float?,
    val trainAccuracyTenths: Int?,
    val validationAccuracyTenths: Int?,
    val validationSampleCount: Int,
    val validationLogLoss: Float? = null,
    val lossHistory: List<Float>,
    val accuracyHistory: List<Float>,
    val onlineHits: Int,
    val onlineAttempts: Int,
    val lastTrainedAtMillis: Long
) {
    val formattedTrainAccuracy: String?
        get() = trainAccuracyTenths?.let { "${it / 10}.${it % 10}%" }

    val formattedValidationAccuracy: String?
        get() = validationAccuracyTenths?.let { "${it / 10}.${it % 10}%" }

    val formattedOnlineAccuracy: String?
        get() = if (onlineAttempts > 0) {
            val tenths = ((onlineHits.toDouble() / onlineAttempts) * 1000.0).toInt().coerceIn(0, 1000)
            "${tenths / 10}.${tenths % 10}%"
        } else {
            null
        }
}

data class BrainTrainingOutcome(
    val snapshot: NeuralBrainSnapshot,
    val epochsRan: Int
)

/**
 * 专门针对梯子开奖（蓝三 / 红三 / 蓝四 / 红四）打造的端侧可训练循环神经网络 AI 大脑（GRU + BPTT + Adam）。
 * 特性：
 * - 100% 内置在 APK 内，零额外下载，零网络依赖，毫秒级本机训练与推理
 * - 真正使用反向传播（BPTT）与 Adam 优化器更新权重，每次喂入新数据都能自主学习并持久化保存记忆权重
 * - 完整记录训练损失曲线（Loss）、训练集拟合度、以及严格的样本外滚动验证准确率（对比 25.0% 随机基准）
 * - 支持增量微调（新数据到达自动学习）与多轮深度训练
 */
class LadderNeuralBrain(
    private val storageFile: File? = null,
    seed: Long = 20261228L,
    private val hiddenDim: Int = 24,
    private val bpttWindow: Int = 24,
    private val l2WeightDecay: Double = 0.0006,
    private val warmupSteps: Int = 12,
    val displayName: String = "均衡主脑"
) {
    // 网络结构超参数 (v3 支持多种子异构集成)
    private val inputDim = 19     // 4 one-hot + color + ladder + 3 streaks + 4 roll10 + 2 roll30 + lag2rep + alt + sin/cos
    private val outputDim = 4     // 蓝三, 红三, 蓝四, 红四
    private val gradClip = 2.0

    // GRU 可训练权重矩阵
    // Update gate: z_t = sigmoid(Wz * [x_t, h_{t-1}] + bz)
    // Reset gate:  r_t = sigmoid(Wr * [x_t, h_{t-1}] + br)
    // Candidate:   c_t = tanh(Wc * [x_t, r_t * h_{t-1}] + bc)
    // Hidden:      h_t = (1 - z_t) * h_{t-1} + z_t * c_t
    // Output:      y_t = softmax(Wo * h_t + bo)
    private val concatDim = inputDim + hiddenDim

    private var wz = DoubleArray(hiddenDim * concatDim)
    private var bz = DoubleArray(hiddenDim)
    private var wr = DoubleArray(hiddenDim * concatDim)
    private var br = DoubleArray(hiddenDim)
    private var wc = DoubleArray(hiddenDim * concatDim)
    private var bc = DoubleArray(hiddenDim)
    private var wo = DoubleArray(outputDim * hiddenDim)
    private var bo = DoubleArray(outputDim)

    // Adam 一阶、二阶矩缓存
    private var mWz = DoubleArray(wz.size); private var vWz = DoubleArray(wz.size)
    private var mBz = DoubleArray(bz.size); private var vBz = DoubleArray(bz.size)
    private var mWr = DoubleArray(wr.size); private var vWr = DoubleArray(wr.size)
    private var mBr = DoubleArray(br.size); private var vBr = DoubleArray(br.size)
    private var mWc = DoubleArray(wc.size); private var vWc = DoubleArray(wc.size)
    private var mBc = DoubleArray(bc.size); private var vBc = DoubleArray(bc.size)
    private var mWo = DoubleArray(wo.size); private var vWo = DoubleArray(wo.size)
    private var mBo = DoubleArray(bo.size); private var vBo = DoubleArray(bo.size)
    private var adamStep = 0

    // 持久化成长与记忆统计
    private var totalTrainedEpochs = 0
    private var trainedRecordCount = 0
    private var lastLoss: Float? = null
    private var trainAccuracyTenths: Int? = null
    private var validationAccuracyTenths: Int? = null
    private var validationSampleCount = 0
    private var validationLogLoss: Float? = null
    private val lossHistory = mutableListOf<Float>()
    private val accuracyHistory = mutableListOf<Float>()
    private var onlineHits = 0
    private var onlineAttempts = 0
    private var lastEvaluatedRecordKey: String? = null
    private var pendingPredictedOutcomeCode: String? = null
    private var pendingForNextIssue: String? = null
    private var lastTrainedAtMillis = 0L

    private val rng = Random(seed)

    val parameterCount: Int
        get() = wz.size + bz.size + wr.size + br.size + wc.size + bc.size + wo.size + bo.size

    init {
        if (!loadFromDisk()) {
            initializeWeights()
        }
    }

    @Synchronized
    private fun initializeWeights() {
        val gateScale = sqrt(1.0 / concatDim)
        val outScale = sqrt(1.0 / hiddenDim)
        fillRandom(wz, gateScale)
        fillRandom(wr, gateScale)
        fillRandom(wc, gateScale)
        fillRandom(wo, outScale)
        // 初始化更新门偏置略微偏向保留记忆
        for (i in 0 until hiddenDim) {
            bz[i] = -0.3
            br[i] = 0.0
            bc[i] = 0.0
        }
        for (i in 0 until outputDim) bo[i] = 0.0
        resetAdam()
    }

    private fun fillRandom(arr: DoubleArray, scale: Double) {
        for (i in arr.indices) {
            arr[i] = (rng.nextGaussian() * scale).coerceIn(-scale * 2.5, scale * 2.5)
        }
    }

    private fun resetAdam() {
        mWz.fill(0.0); vWz.fill(0.0); mBz.fill(0.0); vBz.fill(0.0)
        mWr.fill(0.0); vWr.fill(0.0); mBr.fill(0.0); vBr.fill(0.0)
        mWc.fill(0.0); vWc.fill(0.0); mBc.fill(0.0); vBc.fill(0.0)
        mWo.fill(0.0); vWo.fill(0.0); mBo.fill(0.0); vBo.fill(0.0)
        adamStep = 0
    }

    @Synchronized
    fun resetBrain() {
        initializeWeights()
        totalTrainedEpochs = 0
        trainedRecordCount = 0
        lastLoss = null
        trainAccuracyTenths = null
        validationAccuracyTenths = null
        validationSampleCount = 0
        validationLogLoss = null
        lossHistory.clear()
        accuracyHistory.clear()
        onlineHits = 0
        onlineAttempts = 0
        lastEvaluatedRecordKey = null
        pendingPredictedOutcomeCode = null
        pendingForNextIssue = null
        lastTrainedAtMillis = 0L
        storageFile?.delete()
    }

    @Synchronized
    fun reloadFromDisk(): Boolean = loadFromDisk()

    @Synchronized
    fun getSnapshot(): NeuralBrainSnapshot {
        val level = computeLevel(totalTrainedEpochs, trainedRecordCount)
        return NeuralBrainSnapshot(
            level = level,
            levelTitle = levelTitle(level),
            totalTrainedEpochs = totalTrainedEpochs,
            trainedRecordCount = trainedRecordCount,
            parameterCount = parameterCount,
            lastLoss = lastLoss,
            trainAccuracyTenths = trainAccuracyTenths,
            validationAccuracyTenths = validationAccuracyTenths,
            validationSampleCount = validationSampleCount,
            validationLogLoss = validationLogLoss,
            lossHistory = lossHistory.toList(),
            accuracyHistory = accuracyHistory.toList(),
            onlineHits = onlineHits,
            onlineAttempts = onlineAttempts,
            lastTrainedAtMillis = lastTrainedAtMillis
        )
    }

    /**
     * 当新记录到来时，先评估 AI 上一次预测是否命中（真实成长闭环），再更新待评估目标。
     */
    @Synchronized
    fun evaluateIncomingLatest(latestRecord: LadderRecord?) {
        if (latestRecord == null || latestRecord.outcome == null) return
        if (latestRecord.recordKey == lastEvaluatedRecordKey) return

        val predicted = pendingPredictedOutcomeCode
        val expectedIssue = pendingForNextIssue
        if (predicted != null && (expectedIssue == null || expectedIssue == latestRecord.issueNo)) {
            onlineAttempts++
            if (predicted == latestRecord.outcomeCode) {
                onlineHits++
            }
        }
        lastEvaluatedRecordKey = latestRecord.recordKey
    }

    /**
     * 使用当前全部历史记录（按时间升序）执行真正的 GRU 截断反向传播 + Adam 训练。
     */
    @Synchronized
    fun train(
        recordsChronological: List<LadderRecord>,
        epochs: Int = 25,
        baseLearningRate: Double = 0.015,
        onProgress: ((currentEpoch: Int, totalEpochs: Int, loss: Float) -> Unit)? = null
    ): BrainTrainingOutcome {
        val valid = recordsChronological
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .filter { it.outcome != null }

        if (valid.size < 2) {
            return BrainTrainingOutcome(snapshot = getSnapshot(), epochsRan = 0)
        }

        val features = buildFeatureSequence(valid)
        val targets = IntArray(valid.size) { valid[it].outcome!!.ordinal }

        // 严格划分：前 ~80% 用于训练，最后最多 20%（样本 >= 15 时）用于样本外诚实验证
        val totalTransitions = valid.size - 1
        val valCount = if (totalTransitions >= 14) {
            min(40, max(3, (totalTransitions * 0.2).toInt()))
        } else {
            0
        }
        val trainEndIdx = totalTransitions - valCount // t in [0, trainEndIdx - 1] predicts target[t + 1]

        // 梯度缓存
        val gWz = DoubleArray(wz.size); val gBz = DoubleArray(bz.size)
        val gWr = DoubleArray(wr.size); val gBr = DoubleArray(br.size)
        val gWc = DoubleArray(wc.size); val gBc = DoubleArray(bc.size)
        val gWo = DoubleArray(wo.size); val gBo = DoubleArray(bo.size)

        var lastEpochLoss = 0.0
        val effectiveEpochs = epochs.coerceIn(1, 200)

        for (ep in 1..effectiveEpochs) {
            val lrDecay = 0.5 * (1.0 + cos(PI * (ep - 1).toDouble() / effectiveEpochs.toDouble()))
            val lr = baseLearningRate * (0.25 + 0.75 * lrDecay)

            // 使用 BPTT 窗口遍历训练序列，每一步更新 Adam
            var epochLossSum = 0.0
            var stepCount = 0

            var start = 0
            while (start < trainEndIdx) {
                val end = min(trainEndIdx, start + bpttWindow)
                val segLen = end - start
                if (segLen <= 0) break

                gWz.fill(0.0); gBz.fill(0.0)
                gWr.fill(0.0); gBr.fill(0.0)
                gWc.fill(0.0); gBc.fill(0.0)
                gWo.fill(0.0); gBo.fill(0.0)

                val hStates = Array(segLen + 1) { DoubleArray(hiddenDim) }
                val zStates = Array(segLen) { DoubleArray(hiddenDim) }
                val rStates = Array(segLen) { DoubleArray(hiddenDim) }
                val cStates = Array(segLen) { DoubleArray(hiddenDim) }
                val pStates = Array(segLen) { DoubleArray(outputDim) }
                val xhCache = Array(segLen) { DoubleArray(concatDim) }
                val xrhCache = Array(segLen) { DoubleArray(concatDim) }

                // 如果有前置上下文，做最多 12 步无梯度预热隐藏状态
                val warmupStart = max(0, start - warmupSteps)
                for (t in warmupStart until start) {
                    val nextH = gruStepForwardOnly(features[t], hStates[0])
                    System.arraycopy(nextH, 0, hStates[0], 0, hiddenDim)
                }

                // 前向传播
                for (k in 0 until segLen) {
                    val t = start + k
                    val x = features[t]
                    val hPrev = hStates[k]
                    val xh = xhCache[k]
                    System.arraycopy(x, 0, xh, 0, inputDim)
                    System.arraycopy(hPrev, 0, xh, inputDim, hiddenDim)

                    val z = zStates[k]
                    val r = rStates[k]
                    val c = cStates[k]
                    val hNext = hStates[k + 1]
                    val xrh = xrhCache[k]
                    System.arraycopy(x, 0, xrh, 0, inputDim)

                    for (i in 0 until hiddenDim) {
                        val rowOffset = i * concatDim
                        var sz = bz[i]
                        var sr = br[i]
                        for (j in 0 until concatDim) {
                            val xhj = xh[j]
                            sz += wz[rowOffset + j] * xhj
                            sr += wr[rowOffset + j] * xhj
                        }
                        z[i] = sigmoid(sz)
                        r[i] = sigmoid(sr)
                        xrh[inputDim + i] = r[i] * hPrev[i]
                    }

                    for (i in 0 until hiddenDim) {
                        val rowOffset = i * concatDim
                        var sc = bc[i]
                        for (j in 0 until concatDim) {
                            sc += wc[rowOffset + j] * xrh[j]
                        }
                        c[i] = tanh(sc)
                        hNext[i] = (1.0 - z[i]) * hPrev[i] + z[i] * c[i]
                    }

                    val logits = DoubleArray(outputDim)
                    for (o in 0 until outputDim) {
                        val rowOffset = o * hiddenDim
                        var so = bo[o]
                        for (i in 0 until hiddenDim) {
                            so += wo[rowOffset + i] * hNext[i]
                        }
                        logits[o] = so
                    }
                    val probs = softmax(logits)
                    System.arraycopy(probs, 0, pStates[k], 0, outputDim)

                    val target = targets[t + 1]
                    epochLossSum += -ln(probs[target].coerceIn(1e-7, 1.0))
                    stepCount++
                }

                // 反向传播 (BPTT)
                val dhNext = DoubleArray(hiddenDim)
                for (k in segLen - 1 downTo 0) {
                    val t = start + k
                    val target = targets[t + 1]
                    val hPrev = hStates[k]
                    val hCurr = hStates[k + 1]
                    val z = zStates[k]
                    val r = rStates[k]
                    val c = cStates[k]
                    val p = pStates[k]
                    val xh = xhCache[k]
                    val xrh = xrhCache[k]

                    // Output layer grad: dL/dlogits = p - y
                    val dh = dhNext.copyOf()
                    for (o in 0 until outputDim) {
                        val dLogit = p[o] - if (o == target) 1.0 else 0.0
                        gBo[o] += dLogit
                        val rowOffset = o * hiddenDim
                        for (i in 0 until hiddenDim) {
                            gWo[rowOffset + i] += dLogit * hCurr[i]
                            dh[i] += wo[rowOffset + i] * dLogit
                        }
                    }

                    val dhPrev = DoubleArray(hiddenDim)
                    val dSc = DoubleArray(hiddenDim)
                    val dSz = DoubleArray(hiddenDim)
                    val dSr = DoubleArray(hiddenDim)

                    for (i in 0 until hiddenDim) {
                        val dhi = dh[i]
                        val zi = z[i]
                        val ci = c[i]
                        val hpi = hPrev[i]

                        dhPrev[i] += dhi * (1.0 - zi)
                        val dc = dhi * zi
                        dSc[i] = dc * (1.0 - ci * ci)
                        val dz = dhi * (ci - hpi)
                        dSz[i] = dz * zi * (1.0 - zi)
                    }

                    val dXrhHidden = DoubleArray(hiddenDim)
                    for (i in 0 until hiddenDim) {
                        val rowOffset = i * concatDim
                        val dSci = dSc[i]
                        gBc[i] += dSci
                        for (j in 0 until concatDim) {
                            gWc[rowOffset + j] += dSci * xrh[j]
                        }
                        for (j in 0 until hiddenDim) {
                            dXrhHidden[j] += wc[rowOffset + inputDim + j] * dSci
                        }
                    }

                    for (i in 0 until hiddenDim) {
                        val ri = r[i]
                        val hpi = hPrev[i]
                        dhPrev[i] += dXrhHidden[i] * ri
                        val dr = dXrhHidden[i] * hpi
                        dSr[i] = dr * ri * (1.0 - ri)
                    }

                    for (i in 0 until hiddenDim) {
                        val rowOffset = i * concatDim
                        val dSzi = dSz[i]
                        val dSri = dSr[i]
                        gBz[i] += dSzi
                        gBr[i] += dSri
                        for (j in 0 until concatDim) {
                            val xhj = xh[j]
                            gWz[rowOffset + j] += dSzi * xhj
                            gWr[rowOffset + j] += dSri * xhj
                        }
                        for (j in 0 until hiddenDim) {
                            dhPrev[j] += wz[rowOffset + inputDim + j] * dSzi +
                                wr[rowOffset + inputDim + j] * dSri
                        }
                    }

                    System.arraycopy(dhPrev, 0, dhNext, 0, hiddenDim)
                }

                // 梯度缩放与裁剪
                val scale = 1.0 / segLen
                clipAndScale(gWz, scale); clipAndScale(gBz, scale)
                clipAndScale(gWr, scale); clipAndScale(gBr, scale)
                clipAndScale(gWc, scale); clipAndScale(gBc, scale)
                clipAndScale(gWo, scale); clipAndScale(gBo, scale)

                adamStep++
                adamUpdate(wz, gWz, mWz, vWz, lr, l2WeightDecay)
                adamUpdate(bz, gBz, mBz, vBz, lr, 0.0)
                adamUpdate(wr, gWr, mWr, vWr, lr, l2WeightDecay)
                adamUpdate(br, gBr, mBr, vBr, lr, 0.0)
                adamUpdate(wc, gWc, mWc, vWc, lr, l2WeightDecay)
                adamUpdate(bc, gBc, mBc, vBc, lr, 0.0)
                adamUpdate(wo, gWo, mWo, vWo, lr, l2WeightDecay)
                adamUpdate(bo, gBo, mBo, vBo, lr, 0.0)

                start += bpttWindow
            }

            lastEpochLoss = if (stepCount > 0) epochLossSum / stepCount else 1.3863
            totalTrainedEpochs++

            if (ep == 1 || ep == effectiveEpochs || ep % max(1, effectiveEpochs / 6) == 0) {
                recordLossPoint(lastEpochLoss.toFloat())
            }
            onProgress?.invoke(ep, effectiveEpochs, lastEpochLoss.toFloat())
        }

        // 计算训练集准确率与样本外验证准确率
        val evalResult = evaluateSequence(features, targets, trainEndIdx, valCount)
        trainedRecordCount = valid.size
        lastLoss = lastEpochLoss.toFloat()
        trainAccuracyTenths = evalResult.trainAccTenths
        validationAccuracyTenths = evalResult.valAccTenths
        validationSampleCount = valCount
        validationLogLoss = evalResult.valLogLoss
        lastTrainedAtMillis = System.currentTimeMillis()

        val accForCurve = (evalResult.valAccTenths ?: evalResult.trainAccTenths) / 1000f
        accuracyHistory.add(accForCurve)
        while (accuracyHistory.size > 40) accuracyHistory.removeAt(0)

        saveToDisk()
        return BrainTrainingOutcome(snapshot = getSnapshot(), epochsRan = effectiveEpochs)
    }

    /**
     * 使用当前已训练的 GRU 神经大脑预测下一期 4 项概率，并返回完整 PredictionResult。
     * 若样本不足或尚未训练过，则与基线引擎平滑融合。
     */
    @Synchronized
    fun predictWithBrain(recordsChronological: List<LadderRecord>): PredictionResult {
        val baseline = PredictionEngine.predict(recordsChronological)
        val valid = recordsChronological
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .filter { it.outcome != null }

        if (valid.isEmpty()) return baseline

        val features = buildFeatureSequence(valid)
        val h = DoubleArray(hiddenDim)
        var lastProbs = DoubleArray(outputDim) { 0.25 }

        for (t in features.indices) {
            val (nextH, probs) = gruStepAndPredict(features[t], h)
            System.arraycopy(nextH, 0, h, 0, hiddenDim)
            lastProbs = probs
        }

        // 基于训练轮次与样本外验证 LogLoss 动态调整融合权重（防止过拟合）
        val randomLogLoss = ln(4.0).toFloat()
        val valEdge = validationLogLoss?.let { (randomLogLoss - it).coerceIn(-0.25f, 0.6f) } ?: 0f
        val brainTrust = if (totalTrainedEpochs <= 0) {
            0.0
        } else {
            val baseMaturity = ((totalTrainedEpochs.toDouble() / (totalTrainedEpochs + 10.0)) *
                (valid.size.toDouble() / (valid.size + 6.0))).coerceIn(0.35, 0.90)
            val calibrationAdjust = (valEdge * 0.45).toDouble()
            (baseMaturity + calibrationAdjust).coerceIn(0.25, 0.92)
        }

        val blended = DoubleArray(outputDim) { idx ->
            val baseP = baseline.probabilities[idx].percentTenths / 1000.0
            brainTrust * lastProbs[idx] + (1.0 - brainTrust) * baseP
        }

        val normalizedProbs = PredictionEngine.toNormalizedProbabilities(blended)
        val top = normalizedProbs.maxBy { it.percentTenths }

        // 记录待评估的下一期预测，等下次喂入该期真实结果时自动计入成长统计
        pendingPredictedOutcomeCode = top.outcome.code
        pendingForNextIssue = baseline.nextIssueNo
        saveToDisk()

        return baseline.copy(
            probabilities = normalizedProbs,
            topPrediction = top,
            backtestHitRateTenths = validationAccuracyTenths ?: baseline.backtestHitRateTenths,
            backtestSampleCount = if (validationSampleCount > 0) validationSampleCount else baseline.backtestSampleCount
        )
    }

    /**
     * 仅返回原始未融合的 4 项概率分布（供多种子并行 Bagging 集成与温度校准使用）。
     */
    @Synchronized
    fun predictRawDistribution(recordsChronological: List<LadderRecord>): DoubleArray {
        val valid = recordsChronological
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .filter { it.outcome != null }
        if (valid.isEmpty()) return DoubleArray(outputDim) { 0.25 }

        val features = buildFeatureSequence(valid)
        val h = DoubleArray(hiddenDim)
        var lastProbs = DoubleArray(outputDim) { 0.25 }
        for (t in features.indices) {
            val (nextH, probs) = gruStepAndPredict(features[t], h)
            System.arraycopy(nextH, 0, h, 0, hiddenDim)
            lastProbs = probs
        }
        return lastProbs
    }

    /**
     * 返回严格样本外验证区间的逐期概率预测与真实标签（供集成温度校准与权重优化使用）。
     */
    @Synchronized
    fun getValidationPredictions(recordsChronological: List<LadderRecord>): Pair<List<DoubleArray>, IntArray> {
        val valid = recordsChronological
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .filter { it.outcome != null }
        if (valid.size < 16) return emptyList<DoubleArray>() to IntArray(0)

        val features = buildFeatureSequence(valid)
        val targets = IntArray(valid.size) { valid[it].outcome!!.ordinal }
        val totalTransitions = valid.size - 1
        val valCount = min(40, max(3, (totalTransitions * 0.2).toInt()))
        val trainEndIdx = totalTransitions - valCount

        val h = DoubleArray(hiddenDim)
        val valProbs = ArrayList<DoubleArray>(valCount)
        val valTargets = IntArray(valCount)
        var idx = 0
        for (t in 0 until totalTransitions) {
            val (nextH, probs) = gruStepAndPredict(features[t], h)
            System.arraycopy(nextH, 0, h, 0, hiddenDim)
            if (t >= trainEndIdx && idx < valCount) {
                valProbs.add(probs)
                valTargets[idx] = targets[t + 1]
                idx++
            }
        }
        return valProbs to valTargets
    }

    private data class SequenceEval(
        val trainAccTenths: Int,
        val valAccTenths: Int?,
        val valLogLoss: Float?
    )

    private fun evaluateSequence(
        features: Array<DoubleArray>,
        targets: IntArray,
        trainEndIdx: Int,
        valCount: Int
    ): SequenceEval {
        val h = DoubleArray(hiddenDim)
        var trainHits = 0
        var trainTotal = 0
        var valHits = 0
        var valTotal = 0
        var valLossSum = 0.0

        for (t in 0 until targets.size - 1) {
            val (nextH, probs) = gruStepAndPredict(features[t], h)
            System.arraycopy(nextH, 0, h, 0, hiddenDim)
            val pred = argMax(probs)
            val target = targets[t + 1]
            if (t < trainEndIdx) {
                trainTotal++
                if (pred == target) trainHits++
            } else {
                valTotal++
                if (pred == target) valHits++
                valLossSum += -ln(probs[target].coerceIn(1e-7, 1.0))
            }
        }

        val trainTenths = if (trainTotal > 0) {
            ((trainHits.toDouble() / trainTotal) * 1000.0).toInt().coerceIn(0, 1000)
        } else {
            250
        }
        val valTenths = if (valTotal > 0 && valCount > 0) {
            ((valHits.toDouble() / valTotal) * 1000.0).toInt().coerceIn(0, 1000)
        } else {
            null
        }
        val valLoss = if (valTotal > 0 && valCount > 0) (valLossSum / valTotal).toFloat() else null
        return SequenceEval(trainTenths, valTenths, valLoss)
    }

    private fun gruStepForwardOnly(x: DoubleArray, hPrev: DoubleArray): DoubleArray {
        return gruStepAndPredict(x, hPrev).first
    }

    private fun gruStepAndPredict(x: DoubleArray, hPrev: DoubleArray): Pair<DoubleArray, DoubleArray> {
        val xh = DoubleArray(concatDim)
        System.arraycopy(x, 0, xh, 0, inputDim)
        System.arraycopy(hPrev, 0, xh, inputDim, hiddenDim)

        val z = DoubleArray(hiddenDim)
        val r = DoubleArray(hiddenDim)
        val xrh = DoubleArray(concatDim)
        System.arraycopy(x, 0, xrh, 0, inputDim)

        for (i in 0 until hiddenDim) {
            val rowOffset = i * concatDim
            var sz = bz[i]
            var sr = br[i]
            for (j in 0 until concatDim) {
                sz += wz[rowOffset + j] * xh[j]
                sr += wr[rowOffset + j] * xh[j]
            }
            z[i] = sigmoid(sz)
            r[i] = sigmoid(sr)
            xrh[inputDim + i] = r[i] * hPrev[i]
        }

        val hNext = DoubleArray(hiddenDim)
        for (i in 0 until hiddenDim) {
            val rowOffset = i * concatDim
            var sc = bc[i]
            for (j in 0 until concatDim) {
                sc += wc[rowOffset + j] * xrh[j]
            }
            val c = tanh(sc)
            hNext[i] = (1.0 - z[i]) * hPrev[i] + z[i] * c
        }

        val logits = DoubleArray(outputDim)
        for (o in 0 until outputDim) {
            val rowOffset = o * hiddenDim
            var so = bo[o]
            for (i in 0 until hiddenDim) {
                so += wo[rowOffset + i] * hNext[i]
            }
            logits[o] = so
        }
        return hNext to softmax(logits)
    }

    private fun buildFeatureSequence(records: List<LadderRecord>): Array<DoubleArray> {
        val result = Array(records.size) { DoubleArray(inputDim) }
        val cal = Calendar.getInstance()
        val outcomes = Array(records.size) { records[it].outcome ?: LadderOutcome.BLUE_3 }
        var sameOutcomeStreak = 0
        var sameColorStreak = 0
        var sameLadderStreak = 0
        var prevOutcome: LadderOutcome? = null

        for (i in records.indices) {
            val rec = records[i]
            val out = outcomes[i]
            if (prevOutcome == null) {
                sameOutcomeStreak = 1
                sameColorStreak = 1
                sameLadderStreak = 1
            } else {
                sameOutcomeStreak = if (out == prevOutcome) min(10, sameOutcomeStreak + 1) else 1
                sameColorStreak = if (out.isBlue == prevOutcome.isBlue) min(10, sameColorStreak + 1) else 1
                sameLadderStreak = if (out.ladderCount == prevOutcome.ladderCount) min(10, sameLadderStreak + 1) else 1
            }
            val altFlag = if (prevOutcome != null && prevOutcome.isBlue != out.isBlue) 1.0 else -1.0
            val lag2RepFlag = if (i >= 2 && outcomes[i - 2] == out) 1.0 else -1.0
            prevOutcome = out

            // 近期 10 期分布特征（无泄漏，仅包含当前及之前）
            val r10Start = max(0, i - 9)
            val r10Len = (i - r10Start + 1).toDouble()
            val c10 = IntArray(4)
            for (k in r10Start..i) c10[outcomes[k].ordinal]++

            // 近期 30 期颜色/梯数偏向
            val r30Start = max(0, i - 29)
            val r30Len = (i - r30Start + 1).toDouble()
            var blue30 = 0
            var three30 = 0
            for (k in r30Start..i) {
                if (outcomes[k].isBlue) blue30++
                if (outcomes[k].ladderCount == 3) three30++
            }

            val f = result[i]
            f[out.ordinal] = 1.0
            f[4] = if (out.isBlue) 1.0 else -1.0
            f[5] = if (out.ladderCount == 3) 1.0 else -1.0
            f[6] = sameOutcomeStreak / 10.0
            f[7] = sameColorStreak / 10.0
            f[8] = sameLadderStreak / 10.0
            f[9] = (c10[0] / r10Len) - 0.25
            f[10] = (c10[1] / r10Len) - 0.25
            f[11] = (c10[2] / r10Len) - 0.25
            f[12] = (c10[3] / r10Len) - 0.25
            f[13] = (blue30 / r30Len) - 0.5
            f[14] = (three30 / r30Len) - 0.5
            f[15] = lag2RepFlag
            f[16] = altFlag

            cal.timeInMillis = rec.timestampMillis
            val minuteOfDay = cal.get(Calendar.HOUR_OF_DAY) * 60 + cal.get(Calendar.MINUTE)
            val angle = 2.0 * PI * minuteOfDay / 1440.0
            f[17] = sin(angle)
            f[18] = cos(angle)
        }
        return result
    }

    private fun clipAndScale(grads: DoubleArray, scale: Double) {
        var normSq = 0.0
        for (i in grads.indices) {
            val v = grads[i] * scale
            grads[i] = v
            normSq += v * v
        }
        val norm = sqrt(normSq)
        if (norm > gradClip && norm > 1e-9) {
            val factor = gradClip / norm
            for (i in grads.indices) grads[i] *= factor
        }
    }

    private fun adamUpdate(
        params: DoubleArray,
        grads: DoubleArray,
        m: DoubleArray,
        v: DoubleArray,
        lr: Double,
        decay: Double
    ) {
        val beta1 = 0.9
        val beta2 = 0.999
        val eps = 1e-8
        val b1Corr = 1.0 - Math.pow(beta1, adamStep.toDouble())
        val b2Corr = 1.0 - Math.pow(beta2, adamStep.toDouble())

        for (i in params.indices) {
            val g = grads[i] + decay * params[i]
            val mi = beta1 * m[i] + (1.0 - beta1) * g
            val vi = beta2 * v[i] + (1.0 - beta2) * g * g
            m[i] = mi
            v[i] = vi
            val mHat = mi / b1Corr
            val vHat = vi / b2Corr
            params[i] -= lr * mHat / (sqrt(vHat) + eps)
        }
    }

    private fun recordLossPoint(value: Float) {
        if (value.isFinite()) {
            lossHistory.add(value)
            while (lossHistory.size > 40) lossHistory.removeAt(0)
        }
    }

    private fun computeLevel(epochs: Int, records: Int): Int {
        val xp = epochs + records * 2
        return when {
            xp < 20 -> 1
            xp < 80 -> 2
            xp < 200 -> 3
            xp < 400 -> 4
            xp < 800 -> 5
            xp < 1500 -> 6
            else -> 7
        }
    }

    private fun levelTitle(level: Int): String = when (level) {
        1 -> "初生记忆"
        2 -> "入门感知"
        3 -> "序列学习"
        4 -> "特征熟练"
        5 -> "深度记忆"
        6 -> "高阶推演"
        else -> "完全体大脑"
    }

    private fun sigmoid(x: Double): Double {
        val c = x.coerceIn(-20.0, 20.0)
        return 1.0 / (1.0 + exp(-c))
    }

    private fun softmax(logits: DoubleArray): DoubleArray {
        var maxVal = logits[0]
        for (i in 1 until logits.size) if (logits[i] > maxVal) maxVal = logits[i]
        val exps = DoubleArray(logits.size)
        var sum = 0.0
        for (i in logits.indices) {
            val e = exp((logits[i] - maxVal).coerceIn(-20.0, 20.0))
            exps[i] = e
            sum += e
        }
        if (sum <= 0.0 || !sum.isFinite()) return DoubleArray(logits.size) { 0.25 }
        for (i in exps.indices) exps[i] /= sum
        return exps
    }

    private fun argMax(values: DoubleArray): Int {
        var best = 0
        for (i in 1 until values.size) if (values[i] > values[best]) best = i
        return best
    }

    private fun saveToDisk() {
        val file = storageFile ?: return
        runCatching {
            val sb = StringBuilder()
            fun putLine(k: String, v: String) { sb.append(k).append('=').append(v).append('\n') }
            putLine("version", "2")
            putLine("wz", wz.encodeCsv())
            putLine("bz", bz.encodeCsv())
            putLine("wr", wr.encodeCsv())
            putLine("br", br.encodeCsv())
            putLine("wc", wc.encodeCsv())
            putLine("bc", bc.encodeCsv())
            putLine("wo", wo.encodeCsv())
            putLine("bo", bo.encodeCsv())
            putLine("adamStep", adamStep.toString())
            putLine("totalTrainedEpochs", totalTrainedEpochs.toString())
            putLine("trainedRecordCount", trainedRecordCount.toString())
            lastLoss?.let { putLine("lastLoss", it.toString()) }
            trainAccuracyTenths?.let { putLine("trainAccuracyTenths", it.toString()) }
            validationAccuracyTenths?.let { putLine("validationAccuracyTenths", it.toString()) }
            putLine("validationSampleCount", validationSampleCount.toString())
            validationLogLoss?.let { putLine("validationLogLoss", it.toString()) }
            putLine("lossHistory", lossHistory.joinToString(","))
            putLine("accuracyHistory", accuracyHistory.joinToString(","))
            putLine("onlineHits", onlineHits.toString())
            putLine("onlineAttempts", onlineAttempts.toString())
            lastEvaluatedRecordKey?.let { putLine("lastEvaluatedRecordKey", it) }
            pendingPredictedOutcomeCode?.let { putLine("pendingPredictedOutcomeCode", it) }
            pendingForNextIssue?.let { putLine("pendingForNextIssue", it) }
            putLine("lastTrainedAtMillis", lastTrainedAtMillis.toString())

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
                if (eq > 0) {
                    map[line.substring(0, eq)] = line.substring(eq + 1)
                }
            }
            if (map["version"] != "2") return false
            val lwz = map["wz"]?.decodeDoubleCsv() ?: return false
            if (lwz.size != wz.size) return false
            wz = lwz
            bz = map["bz"]?.decodeDoubleCsv()?.takeIf { it.size == bz.size } ?: return false
            wr = map["wr"]?.decodeDoubleCsv()?.takeIf { it.size == wr.size } ?: return false
            br = map["br"]?.decodeDoubleCsv()?.takeIf { it.size == br.size } ?: return false
            wc = map["wc"]?.decodeDoubleCsv()?.takeIf { it.size == wc.size } ?: return false
            bc = map["bc"]?.decodeDoubleCsv()?.takeIf { it.size == bc.size } ?: return false
            wo = map["wo"]?.decodeDoubleCsv()?.takeIf { it.size == wo.size } ?: return false
            bo = map["bo"]?.decodeDoubleCsv()?.takeIf { it.size == bo.size } ?: return false
            adamStep = map["adamStep"]?.toIntOrNull() ?: 0
            totalTrainedEpochs = map["totalTrainedEpochs"]?.toIntOrNull() ?: 0
            trainedRecordCount = map["trainedRecordCount"]?.toIntOrNull() ?: 0
            lastLoss = map["lastLoss"]?.toFloatOrNull()
            trainAccuracyTenths = map["trainAccuracyTenths"]?.toIntOrNull()
            validationAccuracyTenths = map["validationAccuracyTenths"]?.toIntOrNull()
            validationSampleCount = map["validationSampleCount"]?.toIntOrNull() ?: 0
            validationLogLoss = map["validationLogLoss"]?.toFloatOrNull()
            lossHistory.clear()
            map["lossHistory"]?.split(',')?.forEach { token ->
                token.toFloatOrNull()?.takeIf { it.isFinite() }?.let { lossHistory.add(it) }
            }
            accuracyHistory.clear()
            map["accuracyHistory"]?.split(',')?.forEach { token ->
                token.toFloatOrNull()?.takeIf { it.isFinite() }?.let { accuracyHistory.add(it) }
            }
            onlineHits = map["onlineHits"]?.toIntOrNull() ?: 0
            onlineAttempts = map["onlineAttempts"]?.toIntOrNull() ?: 0
            lastEvaluatedRecordKey = map["lastEvaluatedRecordKey"]?.takeIf { it.isNotBlank() }
            pendingPredictedOutcomeCode = map["pendingPredictedOutcomeCode"]?.takeIf { it.isNotBlank() }
            pendingForNextIssue = map["pendingForNextIssue"]?.takeIf { it.isNotBlank() }
            lastTrainedAtMillis = map["lastTrainedAtMillis"]?.toLongOrNull() ?: 0L
            true
        }.getOrDefault(false)
    }

    private fun DoubleArray.encodeCsv(): String {
        val sb = StringBuilder(size * 8)
        for (i in indices) {
            if (i > 0) sb.append(',')
            val v = this[i]
            sb.append(if (v.isFinite()) v else 0.0)
        }
        return sb.toString()
    }

    private fun String.decodeDoubleCsv(): DoubleArray {
        if (isBlank()) return DoubleArray(0)
        val parts = split(',')
        return DoubleArray(parts.size) { parts[it].toDouble() }
    }
}
