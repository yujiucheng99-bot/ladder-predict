package com.example.ai

import com.example.data.LadderRecord
import com.example.domain.PredictionEngine
import com.example.domain.PredictionResult
import com.example.domain.PrototypeFactorBrain
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import java.io.File
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.exp
import kotlin.math.ln

data class EnsembleMemberStat(
    val name: String,
    val hiddenDim: Int,
    val window: Int,
    val parameterCount: Int,
    val weightPercent: Int,
    val valAccTenths: Int?,
    val valLogLoss: Float?
)

data class EnsembleSnapshot(
    val primarySnapshot: NeuralBrainSnapshot,
    val memberStats: List<EnsembleMemberStat>,
    val totalParameterCount: Int,
    val optimalTemperature: Float,
    val ensembleValLogLoss: Float?,
    val ensembleValAccTenths: Int?,
    val memberCount: Int,
    val beatingRandomCount: Int = 0,
    val poolMode: String = "线性池",
    val shrinkagePercent: Int = 0,
    val infoGainBits: Float? = null
)

/**
 * 14 脑 7 大家族异构并行集成器（v5 手机满载巅峰版）：
 * 1) 8 个多尺度 GRU 循环神经网络（H=24..72, W=8..72，匹配 8 核并行调度）
 * 2) 时序滑动窗口残差 MLP（16 阶平铺窗口）
 * 3) 多滞后拉普拉斯平滑朴素贝叶斯（Lag 1..12）
 * 4) 多尺度膨胀门控因果卷积 TCN（dilation = 1, 2, 4, 8）
 * 5) 因果检索注意力网络（Induction Head，24 期动态相似形态匹配）
 * 6) 多分类梯度提升决策树 GBDT（24 维领域特征，20 轮提升树桩）
 * 7) 变阶上下文树 PPM-C（0..10 阶信息论序列最优回退）
 *
 * 元学习器（Meta-Combiner）：
 * - 在严格样本外验证尾部对齐区间上自动对比「线性池」与「对数池」
 * - 联合网格搜索温度系数 T 与贝叶斯均匀先验收缩系数 α（真随机噪声下自动回缩防过拟合）
 */
class NeuralEnsembleManager(private val filesDir: File?) {

    private data class GruSpec(
        val name: String,
        val fileName: String,
        val seed: Long,
        val hiddenDim: Int,
        val bpttWindow: Int,
        val l2Decay: Double,
        val warmup: Int,
        val baseLr: Double
    )

    private val gruSpecs = listOf(
        GruSpec("超短敏锐", "neural_brain_m1.json", 20261201L, hiddenDim = 24, bpttWindow = 8, l2Decay = 0.0010, warmup = 6, baseLr = 0.018),
        GruSpec("短期锐利", "neural_brain_m2.json", 20261202L, hiddenDim = 32, bpttWindow = 16, l2Decay = 0.0008, warmup = 8, baseLr = 0.016),
        GruSpec("均衡主脑", "neural_brain.json", 20261228L, hiddenDim = 40, bpttWindow = 24, l2Decay = 0.0007, warmup = 12, baseLr = 0.014),
        GruSpec("中长记忆", "neural_brain_m4.json", 20261204L, hiddenDim = 48, bpttWindow = 36, l2Decay = 0.0009, warmup = 16, baseLr = 0.012),
        GruSpec("超长记忆", "neural_brain_m5.json", 20261205L, hiddenDim = 56, bpttWindow = 48, l2Decay = 0.0012, warmup = 20, baseLr = 0.010),
        GruSpec("高正则抗噪", "neural_brain_m6.json", 20261206L, hiddenDim = 32, bpttWindow = 24, l2Decay = 0.0028, warmup = 10, baseLr = 0.013),
        GruSpec("深层容量", "neural_brain_m7.json", 20261207L, hiddenDim = 64, bpttWindow = 56, l2Decay = 0.0016, warmup = 18, baseLr = 0.009),
        GruSpec("极宽窗口", "neural_brain_m8.json", 20261208L, hiddenDim = 72, bpttWindow = 72, l2Decay = 0.0020, warmup = 24, baseLr = 0.008)
    )

    private val gruMembers: List<LadderNeuralBrain> = gruSpecs.map { spec ->
        LadderNeuralBrain(
            storageFile = filesDir?.let { File(it, spec.fileName) },
            seed = spec.seed,
            hiddenDim = spec.hiddenDim,
            bpttWindow = spec.bpttWindow,
            l2WeightDecay = spec.l2Decay,
            warmupSteps = spec.warmup,
            displayName = spec.name
        )
    }

    private val mlpBrain = TemporalMlpBrain(
        storageFile = filesDir?.let { File(it, "neural_mlp.json") },
        seed = 20261299L,
        lagWindow = 16,
        hidden1 = 48,
        hidden2 = 24,
        l2Decay = 0.0012,
        displayName = "时序MLP"
    )

    private val bayesBrain = MultiLagNaiveBayesBrain(
        maxLag = 12,
        displayName = "贝叶斯"
    )

    private val tcnBrain = DilatedTcnBrain(
        storageFile = filesDir?.let { File(it, "neural_tcn.json") },
        seed = 20261301L,
        channels = 32,
        ffnDim = 48,
        l2Decay = 0.0014,
        displayName = "膨胀TCN"
    )

    private val attentionBrain = TinyAttentionBrain(
        storageFile = filesDir?.let { File(it, "neural_attn.json") },
        seed = 20261302L,
        window = 24,
        dModel = 32,
        ffnDim = 48,
        l2Decay = 0.0012,
        displayName = "注意力"
    )

    private val gbdtBrain = GradientBoostedBrain(
        numRounds = 20,
        learningRate = 0.14,
        lambdaReg = 6.0,
        displayName = "提升树"
    )

    private val contextTreeBrain = ContextTreeBrain(
        maxOrder = 10,
        displayName = "上下文树"
    )

    private val prototypeBrain = PrototypeFactorBrain(
        displayName = "原型解构"
    )

    // 8 GRUs + MLP + Naive Bayes + Dilated TCN + Tiny Attention + GBDT + Context Tree + Prototype Factorizer = 15 brains
    val memberCount: Int = gruSpecs.size + 7

    private val metaFile: File? = filesDir?.let { File(it, "neural_ensemble_meta.txt") }

    @Volatile private var memberWeights: DoubleArray = DoubleArray(memberCount) { 1.0 / memberCount }
    @Volatile private var optimalTemperature: Float = 1.0f
    @Volatile private var optimalShrinkage: Float = 0.0f
    @Volatile private var useLogPool: Boolean = false
    @Volatile private var ensembleValLogLoss: Float? = null
    @Volatile private var ensembleValAccTenths: Int? = null
    @Volatile private var lastPendingIssue: String? = null
    @Volatile private var lastPendingCode: String? = null

    init {
        loadMeta()
    }

    val totalParameterCount: Int
        get() = gruMembers.sumOf { it.parameterCount } +
            mlpBrain.parameterCount +
            bayesBrain.parameterCount +
            tcnBrain.parameterCount +
            attentionBrain.parameterCount +
            gbdtBrain.parameterCount +
            contextTreeBrain.parameterCount +
            prototypeBrain.parameterCount

    val primaryBrain: LadderNeuralBrain
        get() = gruMembers[2]

    fun reloadAllFromDisk() {
        gruMembers.forEach { it.reloadFromDisk() }
        mlpBrain.reloadFromDisk()
        tcnBrain.reloadFromDisk()
        attentionBrain.reloadFromDisk()
        loadMeta()
    }

    fun evaluateIncomingLatest(latest: LadderRecord?) {
        primaryBrain.evaluateIncomingLatest(latest)
    }

    fun resetAll() {
        gruMembers.forEach { it.resetBrain() }
        mlpBrain.reset()
        bayesBrain.reset()
        tcnBrain.reset()
        attentionBrain.reset()
        gbdtBrain.reset()
        contextTreeBrain.reset()
        prototypeBrain.reset()
        memberWeights = DoubleArray(memberCount) { 1.0 / memberCount }
        optimalTemperature = 1.0f
        optimalShrinkage = 0.0f
        useLogPool = false
        ensembleValLogLoss = null
        ensembleValAccTenths = null
        lastPendingIssue = null
        lastPendingCode = null
        metaFile?.delete()
    }

    suspend fun trainAllParallel(
        recordsChronological: List<LadderRecord>,
        epochs: Int,
        onProgress: ((completedEpochs: Int, totalTargetEpochs: Int, avgLoss: Float) -> Unit)? = null
    ): EnsembleSnapshot = coroutineScope {
        val validCount = recordsChronological.count { it.outcome != null }
        if (validCount < 2) {
            return@coroutineScope getSnapshot()
        }

        val totalSteps = epochs * memberCount
        val completedSteps = AtomicInteger(0)

        val gruJobs = gruMembers.mapIndexed { idx, brain ->
            val lr = gruSpecs[idx].baseLr
            async(Dispatchers.Default) {
                brain.train(
                    recordsChronological = recordsChronological,
                    epochs = epochs,
                    baseLearningRate = lr
                ) { _, _, loss ->
                    val done = completedSteps.incrementAndGet()
                    if (done == totalSteps || done % 8 == 0) {
                        onProgress?.invoke(done.coerceAtMost(totalSteps), totalSteps, loss)
                    }
                }
            }
        }

        val mlpJob = async(Dispatchers.Default) {
            mlpBrain.train(recordsChronological, epochs = epochs, baseLr = 0.008) { _, _, loss ->
                val done = completedSteps.incrementAndGet()
                if (done == totalSteps || done % 8 == 0) {
                    onProgress?.invoke(done.coerceAtMost(totalSteps), totalSteps, loss)
                }
            }
        }

        val tcnJob = async(Dispatchers.Default) {
            tcnBrain.train(recordsChronological, epochs = epochs, baseLr = 0.008) { _, _, loss ->
                val done = completedSteps.incrementAndGet()
                if (done == totalSteps || done % 8 == 0) {
                    onProgress?.invoke(done.coerceAtMost(totalSteps), totalSteps, loss)
                }
            }
        }

        val attnJob = async(Dispatchers.Default) {
            attentionBrain.train(recordsChronological, epochs = epochs, baseLr = 0.008) { _, _, loss ->
                val done = completedSteps.incrementAndGet()
                if (done == totalSteps || done % 8 == 0) {
                    onProgress?.invoke(done.coerceAtMost(totalSteps), totalSteps, loss)
                }
            }
        }

        val analyticJob = async(Dispatchers.Default) {
            bayesBrain.evaluateValidation(recordsChronological)
            val done1 = completedSteps.addAndGet(epochs)
            onProgress?.invoke(done1.coerceAtMost(totalSteps), totalSteps, bayesBrain.getStats().third ?: 1.386f)

            gbdtBrain.train(recordsChronological)
            val done2 = completedSteps.addAndGet(epochs)
            onProgress?.invoke(done2.coerceAtMost(totalSteps), totalSteps, gbdtBrain.getStats().third ?: 1.386f)

            contextTreeBrain.evaluateValidation(recordsChronological)
            val done3 = completedSteps.addAndGet(epochs)
            onProgress?.invoke(done3.coerceAtMost(totalSteps), totalSteps, contextTreeBrain.getStats().third ?: 1.386f)

            prototypeBrain.evaluateValidation(recordsChronological)
            val done4 = completedSteps.addAndGet(epochs)
            onProgress?.invoke(done4.coerceAtMost(totalSteps), totalSteps, prototypeBrain.getStats().third ?: 1.386f)
        }

        gruJobs.awaitAll()
        mlpJob.await()
        tcnJob.await()
        attnJob.await()
        analyticJob.await()

        calibrateMetaCombiner(recordsChronological)
        saveMeta()
        getSnapshot()
    }

    private fun calibrateMetaCombiner(recordsChronological: List<LadderRecord>) {
        val allValPairs: List<Pair<List<DoubleArray>, IntArray>> = buildList {
            gruMembers.forEach { add(it.getValidationPredictions(recordsChronological)) }
            add(mlpBrain.getValidationPredictions(recordsChronological))
            add(bayesBrain.evaluateValidation(recordsChronological))
            add(tcnBrain.getValidationPredictions(recordsChronological))
            add(attentionBrain.getValidationPredictions(recordsChronological))
            add(gbdtBrain.getValidationPredictions(recordsChronological))
            add(contextTreeBrain.evaluateValidation(recordsChronological))
            add(prototypeBrain.evaluateValidation(recordsChronological))
        }

        val nonEmpty = allValPairs.filter { it.second.isNotEmpty() && it.first.size == it.second.size }
        val commonLen = nonEmpty.minOfOrNull { it.second.size } ?: 0

        if (commonLen <= 0) {
            memberWeights = DoubleArray(memberCount) { 1.0 / memberCount }
            optimalTemperature = 1.0f
            optimalShrinkage = 0.0f
            useLogPool = false
            ensembleValLogLoss = null
            ensembleValAccTenths = null
            return
        }

        val refTargets = nonEmpty.first().second
        val alignedTargets = IntArray(commonLen) { i -> refTargets[refTargets.size - commonLen + i] }
        val alignedPreds: List<List<DoubleArray>?> = allValPairs.map { pair ->
            if (pair.first.size >= commonLen) {
                pair.first.subList(pair.first.size - commonLen, pair.first.size)
            } else {
                null
            }
        }

        val randomLl = ln(4.0)
        val memberLosses = DoubleArray(memberCount) { mIdx ->
            val preds = alignedPreds[mIdx]
            if (preds == null || preds.size != commonLen) {
                randomLl + 0.30
            } else {
                var sum = 0.0
                for (i in 0 until commonLen) {
                    sum += -ln(preds[i][alignedTargets[i]].coerceIn(1e-6, 1.0))
                }
                sum / commonLen
            }
        }

        val minLoss = memberLosses.minOrNull() ?: randomLl
        val rawW = DoubleArray(memberCount) { mIdx ->
            val loss = memberLosses[mIdx]
            // 样本外表现劣于随机基线（ln(4)=1.386）的模型自动施加惩罚降权，抑制过拟合
            val penalty = if (loss > randomLl) (loss - randomLl) * 3.5 else 0.0
            exp(-((loss - minLoss) * 2.6 + penalty)).coerceAtLeast(0.01)
        }
        val wSum = rawW.sum().coerceAtLeast(1e-9)
        memberWeights = DoubleArray(memberCount) { rawW[it] / wSum }

        val linearVal = Array(commonLen) { i ->
            val d = DoubleArray(4)
            var active = 0.0
            for (mIdx in 0 until memberCount) {
                val p = alignedPreds[mIdx]?.getOrNull(i) ?: continue
                val w = memberWeights[mIdx]
                active += w
                for (c in 0 until 4) d[c] += w * p[c]
            }
            if (active > 1e-6) DoubleArray(4) { d[it] / active } else DoubleArray(4) { 0.25 }
        }

        val logVal = Array(commonLen) { i ->
            val logP = DoubleArray(4)
            var active = 0.0
            for (mIdx in 0 until memberCount) {
                val p = alignedPreds[mIdx]?.getOrNull(i) ?: continue
                val w = memberWeights[mIdx]
                active += w
                for (c in 0 until 4) logP[c] += w * ln(p[c].coerceIn(1e-6, 1.0))
            }
            if (active > 1e-6) {
                val mx = logP.maxOrNull() ?: 0.0
                val ex = DoubleArray(4) { exp((logP[it] - mx).coerceIn(-20.0, 20.0)) }
                val s = ex.sum().coerceAtLeast(1e-9)
                DoubleArray(4) { ex[it] / s }
            } else {
                DoubleArray(4) { 0.25 }
            }
        }

        // 2D 网格搜索：池化模式 × 温度系数 T × 贝叶斯均匀先验收缩系数 α
        val tempGrid = floatArrayOf(0.65f, 0.85f, 1.0f, 1.25f, 1.5f, 2.0f, 2.8f)
        val shrinkGrid = floatArrayOf(0.0f, 0.15f, 0.30f, 0.45f, 0.65f, 0.85f)

        var bestUseLog = false
        var bestTemp = 1.0f
        var bestShrink = 0.0f
        var bestLl = Double.POSITIVE_INFINITY
        var bestHits = 0

        for (tryLog in booleanArrayOf(false, true)) {
            val baseVal = if (tryLog) logVal else linearVal
            for (temp in tempGrid) {
                val tempArr = Array(commonLen) { i -> applyTemperature(baseVal[i], temp.toDouble()) }
                for (shrink in shrinkGrid) {
                    var llSum = 0.0
                    var hits = 0
                    val keep = 1.0 - shrink.toDouble()
                    val uniformPart = shrink.toDouble() * 0.25
                    for (i in 0 until commonLen) {
                        val cal = DoubleArray(4) { c -> keep * tempArr[i][c] + uniformPart }
                        llSum += -ln(cal[alignedTargets[i]].coerceIn(1e-6, 1.0))
                        var bestC = 0
                        for (c in 1 until 4) if (cal[c] > cal[bestC]) bestC = c
                        if (bestC == alignedTargets[i]) hits++
                    }
                    val avgLl = llSum / commonLen
                    if (avgLl < bestLl) {
                        bestLl = avgLl
                        bestUseLog = tryLog
                        bestTemp = temp
                        bestShrink = shrink
                        bestHits = hits
                    }
                }
            }
        }

        useLogPool = bestUseLog
        optimalTemperature = bestTemp
        optimalShrinkage = bestShrink
        ensembleValLogLoss = bestLl.toFloat()
        ensembleValAccTenths = ((bestHits.toDouble() / commonLen) * 1000.0).toInt().coerceIn(0, 1000)
    }

    fun predictWithEnsemble(recordsChronological: List<LadderRecord>): PredictionResult {
        val baseline = PredictionEngine.predict(recordsChronological)
        val valid = recordsChronological
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .filter { it.outcome != null }
        if (valid.isEmpty()) return baseline

        val primarySnap = primaryBrain.getSnapshot()
        val anyNeuralTrained = primarySnap.totalTrainedEpochs > 0 ||
            mlpBrain.getStats().first > 0 ||
            tcnBrain.getStats().first > 0 ||
            attentionBrain.getStats().first > 0 ||
            gruMembers.any { it.getSnapshot().totalTrainedEpochs > 0 }

        if (!anyNeuralTrained) return baseline

        val preds = mutableListOf<Pair<Double, DoubleArray>>()
        gruMembers.forEachIndexed { idx, brain ->
            if (brain.getSnapshot().totalTrainedEpochs > 0) {
                preds.add(memberWeights[idx] to brain.predictRawDistribution(valid))
            }
        }
        if (mlpBrain.getStats().first > 0) {
            preds.add(memberWeights[8] to mlpBrain.predictRawDistribution(valid))
        }
        if (valid.size >= 4) {
            preds.add(memberWeights[9] to bayesBrain.predictRawDistribution(valid))
        }
        if (tcnBrain.getStats().first > 0) {
            preds.add(memberWeights[10] to tcnBrain.predictRawDistribution(valid))
        }
        if (attentionBrain.getStats().first > 0) {
            preds.add(memberWeights[11] to attentionBrain.predictRawDistribution(valid))
        }
        if (gbdtBrain.getStats().first > 0) {
            preds.add(memberWeights[12] to gbdtBrain.predictRawDistribution(valid))
        }
        if (valid.size >= 4) {
            preds.add(memberWeights[13] to contextTreeBrain.predictRawDistribution(valid))
        }
        if (valid.size >= 2) {
            preds.add(memberWeights[14] to prototypeBrain.predictRawDistribution(valid))
        }

        val activeSum = preds.sumOf { it.first }
        if (activeSum <= 1e-6) return baseline

        val pooledRaw = if (useLogPool) {
            val logP = DoubleArray(4)
            for ((w, d) in preds) {
                val nw = w / activeSum
                for (c in 0 until 4) logP[c] += nw * ln(d[c].coerceIn(1e-6, 1.0))
            }
            val mx = logP.maxOrNull() ?: 0.0
            val ex = DoubleArray(4) { exp((logP[it] - mx).coerceIn(-20.0, 20.0)) }
            val s = ex.sum().coerceAtLeast(1e-9)
            DoubleArray(4) { ex[it] / s }
        } else {
            val lin = DoubleArray(4)
            for ((w, d) in preds) {
                val nw = w / activeSum
                for (c in 0 until 4) lin[c] += nw * d[c]
            }
            lin
        }

        val tempCalibrated = applyTemperature(pooledRaw, optimalTemperature.toDouble())
        val keep = 1.0 - optimalShrinkage.toDouble()
        val shrunk = DoubleArray(4) { c -> keep * tempCalibrated[c] + optimalShrinkage.toDouble() * 0.25 }

        val randomLl = ln(4.0).toFloat()
        val valEdge = ensembleValLogLoss?.let { (randomLl - it).coerceIn(-0.25f, 0.7f) } ?: 0f
        val maturity = ((primarySnap.totalTrainedEpochs.toDouble() / (primarySnap.totalTrainedEpochs + 8.0)) *
            (valid.size.toDouble() / (valid.size + 6.0))).coerceIn(0.35, 0.90)
        val neuralShare = (maturity + valEdge * 0.4).coerceIn(0.20, 0.90)

        val blended = DoubleArray(4) { c ->
            val baseP = baseline.probabilities[c].percentTenths / 1000.0
            neuralShare * shrunk[c] + (1.0 - neuralShare) * baseP
        }

        val normalizedProbs = PredictionEngine.toNormalizedProbabilities(blended)
        val top = normalizedProbs.maxBy { it.percentTenths }
        lastPendingCode = top.outcome.code
        lastPendingIssue = baseline.nextIssueNo

        primaryBrain.predictWithBrain(valid)

        return baseline.copy(
            probabilities = normalizedProbs,
            topPrediction = top,
            backtestHitRateTenths = ensembleValAccTenths ?: baseline.backtestHitRateTenths,
            backtestSampleCount = if (primarySnap.validationSampleCount > 0) primarySnap.validationSampleCount else baseline.backtestSampleCount
        )
    }

    fun getSnapshot(): EnsembleSnapshot {
        val stats = buildList {
            gruMembers.forEachIndexed { idx, brain ->
                val s = brain.getSnapshot()
                add(
                    EnsembleMemberStat(
                        name = gruSpecs[idx].name,
                        hiddenDim = gruSpecs[idx].hiddenDim,
                        window = gruSpecs[idx].bpttWindow,
                        parameterCount = brain.parameterCount,
                        weightPercent = (memberWeights[idx] * 100.0).toInt().coerceIn(0, 100),
                        valAccTenths = s.validationAccuracyTenths,
                        valLogLoss = s.validationLogLoss
                    )
                )
            }
            val (_, mlpAcc, mlpLl) = mlpBrain.getStats()
            add(EnsembleMemberStat(mlpBrain.displayName, 48, mlpBrain.lagWindow, mlpBrain.parameterCount, (memberWeights[8] * 100.0).toInt().coerceIn(0, 100), mlpAcc, mlpLl))
            val (_, bayesAcc, bayesLl) = bayesBrain.getStats()
            add(EnsembleMemberStat(bayesBrain.displayName, 12, 12, bayesBrain.parameterCount, (memberWeights[9] * 100.0).toInt().coerceIn(0, 100), bayesAcc, bayesLl))
            val (_, tcnAcc, tcnLl) = tcnBrain.getStats()
            add(EnsembleMemberStat(tcnBrain.displayName, 32, 32, tcnBrain.parameterCount, (memberWeights[10] * 100.0).toInt().coerceIn(0, 100), tcnAcc, tcnLl))
            val (_, attnAcc, attnLl) = attentionBrain.getStats()
            add(EnsembleMemberStat(attentionBrain.displayName, 32, attentionBrain.window, attentionBrain.parameterCount, (memberWeights[11] * 100.0).toInt().coerceIn(0, 100), attnAcc, attnLl))
            val (_, gbdtAcc, gbdtLl) = gbdtBrain.getStats()
            add(EnsembleMemberStat(gbdtBrain.displayName, 20, 30, gbdtBrain.parameterCount, (memberWeights[12] * 100.0).toInt().coerceIn(0, 100), gbdtAcc, gbdtLl))
            val (_, ppmAcc, ppmLl) = contextTreeBrain.getStats()
            add(EnsembleMemberStat(contextTreeBrain.displayName, 10, 10, contextTreeBrain.parameterCount, (memberWeights[13] * 100.0).toInt().coerceIn(0, 100), ppmAcc, ppmLl))
            val (_, protoAcc, protoLl) = prototypeBrain.getStats()
            add(EnsembleMemberStat(prototypeBrain.displayName, 2, 24, prototypeBrain.parameterCount, (memberWeights[14] * 100.0).toInt().coerceIn(0, 100), protoAcc, protoLl))
        }
        val randomLl = ln(4.0)
        val beating = stats.count { it.valLogLoss != null && it.valLogLoss < randomLl.toFloat() }
        val gainBits = ensembleValLogLoss?.let { ((randomLl - it.toDouble()) / ln(2.0)).toFloat() }
        return EnsembleSnapshot(
            primarySnapshot = primaryBrain.getSnapshot(),
            memberStats = stats,
            totalParameterCount = totalParameterCount,
            optimalTemperature = optimalTemperature,
            ensembleValLogLoss = ensembleValLogLoss,
            ensembleValAccTenths = ensembleValAccTenths,
            memberCount = memberCount,
            beatingRandomCount = beating,
            poolMode = if (useLogPool) "对数池" else "线性池",
            shrinkagePercent = (optimalShrinkage * 100f).toInt().coerceIn(0, 100),
            infoGainBits = gainBits
        )
    }

    private fun applyTemperature(probs: DoubleArray, temperature: Double): DoubleArray {
        val t = temperature.coerceIn(0.35, 4.0)
        val logits = DoubleArray(probs.size) { ln(probs[it].coerceIn(1e-7, 1.0)) / t }
        val maxLogit = logits.maxOrNull() ?: 0.0
        val exps = DoubleArray(probs.size) { exp((logits[it] - maxLogit).coerceIn(-20.0, 20.0)) }
        val sum = exps.sum().coerceAtLeast(1e-9)
        return DoubleArray(probs.size) { exps[it] / sum }
    }

    private fun saveMeta() {
        val file = metaFile ?: return
        runCatching {
            val sb = StringBuilder()
            sb.append("version=3\n")
            sb.append("weights=").append(memberWeights.joinToString(",")).append('\n')
            sb.append("temp=").append(optimalTemperature).append('\n')
            sb.append("shrink=").append(optimalShrinkage).append('\n')
            sb.append("logPool=").append(useLogPool).append('\n')
            ensembleValLogLoss?.let { sb.append("valLl=").append(it).append('\n') }
            ensembleValAccTenths?.let { sb.append("valAcc=").append(it).append('\n') }
            file.writeText(sb.toString())
        }
    }

    private fun loadMeta() {
        val file = metaFile ?: return
        if (!file.exists()) return
        runCatching {
            val map = mutableMapOf<String, String>()
            file.readLines().forEach { line ->
                val eq = line.indexOf('=')
                if (eq > 0) map[line.substring(0, eq)] = line.substring(eq + 1)
            }
            val parsedW = map["weights"]?.split(',')?.mapNotNull { it.toDoubleOrNull() }
            if (parsedW != null && parsedW.size == memberCount) {
                val sum = parsedW.sum().coerceAtLeast(1e-9)
                memberWeights = DoubleArray(memberCount) { parsedW[it] / sum }
            }
            optimalTemperature = map["temp"]?.toFloatOrNull()?.coerceIn(0.35f, 4.0f) ?: 1.0f
            optimalShrinkage = map["shrink"]?.toFloatOrNull()?.coerceIn(0.0f, 0.9f) ?: 0.0f
            useLogPool = map["logPool"]?.toBooleanStrictOrNull() ?: false
            ensembleValLogLoss = map["valLl"]?.toFloatOrNull()
            ensembleValAccTenths = map["valAcc"]?.toIntOrNull()
        }
    }
}
