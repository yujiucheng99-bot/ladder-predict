package com.example.ai

import com.example.data.LadderRecord
import com.example.domain.PredictionEngine
import com.example.domain.PredictionResult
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
    val memberCount: Int
)

/**
 * 5 脑异构并行 Bagging GRU 集成器（v3 强化版）：
 * - 并行调度手机多核 CPU 训练 5 个不同隐层宽度、不同记忆窗口与不同正则强度的 GRU 网络
 * - 在严格样本外验证区间上自动搜索最优温度系数（Temperature Scaling）做概率校准
 * - 根据样本外 Log-Loss 自动分配投票权重（低于随机 1.386 基准的模型显著降权，防止过拟合）
 */
class NeuralEnsembleManager(private val filesDir: File?) {

    private data class MemberSpec(
        val name: String,
        val fileName: String,
        val seed: Long,
        val hiddenDim: Int,
        val bpttWindow: Int,
        val l2Decay: Double,
        val warmup: Int,
        val baseLr: Double
    )

    private val specs = listOf(
        MemberSpec("短期锐利", "neural_brain_m1.json", 20261201L, hiddenDim = 16, bpttWindow = 12, l2Decay = 0.0008, warmup = 8, baseLr = 0.018),
        MemberSpec("均衡主脑", "neural_brain.json", 20261228L, hiddenDim = 24, bpttWindow = 24, l2Decay = 0.0006, warmup = 12, baseLr = 0.015),
        MemberSpec("长记忆脑", "neural_brain_m3.json", 20261203L, hiddenDim = 32, bpttWindow = 32, l2Decay = 0.0010, warmup = 16, baseLr = 0.012),
        MemberSpec("高正则稳健", "neural_brain_m4.json", 20261204L, hiddenDim = 20, bpttWindow = 18, l2Decay = 0.0020, warmup = 10, baseLr = 0.014),
        MemberSpec("深度非线性", "neural_brain_m5.json", 20261205L, hiddenDim = 28, bpttWindow = 28, l2Decay = 0.0004, warmup = 14, baseLr = 0.011)
    )

    private val members: List<LadderNeuralBrain> = specs.map { spec ->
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

    private val metaFile: File? = filesDir?.let { File(it, "neural_ensemble_meta.txt") }

    @Volatile private var memberWeights: DoubleArray = DoubleArray(specs.size) { 1.0 / specs.size }
    @Volatile private var optimalTemperature: Float = 1.0f
    @Volatile private var ensembleValLogLoss: Float? = null
    @Volatile private var ensembleValAccTenths: Int? = null
    @Volatile private var lastPendingIssue: String? = null
    @Volatile private var lastPendingCode: String? = null

    init {
        loadMeta()
    }

    val totalParameterCount: Int
        get() = members.sumOf { it.parameterCount }

    val primaryBrain: LadderNeuralBrain
        get() = members[1]

    fun reloadAllFromDisk() {
        members.forEach { it.reloadFromDisk() }
        loadMeta()
    }

    fun evaluateIncomingLatest(latest: LadderRecord?) {
        primaryBrain.evaluateIncomingLatest(latest)
    }

    fun resetAll() {
        members.forEach { it.resetBrain() }
        memberWeights = DoubleArray(specs.size) { 1.0 / specs.size }
        optimalTemperature = 1.0f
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

        val totalSteps = epochs * members.size
        val completedSteps = AtomicInteger(0)

        members.mapIndexed { idx, brain ->
            val lr = specs[idx].baseLr
            async(Dispatchers.Default) {
                brain.train(
                    recordsChronological = recordsChronological,
                    epochs = epochs,
                    baseLearningRate = lr
                ) { _, _, loss ->
                    val done = completedSteps.incrementAndGet()
                    if (done == totalSteps || done % 3 == 0) {
                        onProgress?.invoke(done, totalSteps, loss)
                    }
                }
            }
        }.awaitAll()

        // 样本外权重优化与温度校准
        calibrateWeightsAndTemperature(recordsChronological)
        saveMeta()
        getSnapshot()
    }

    private fun calibrateWeightsAndTemperature(recordsChronological: List<LadderRecord>) {
        val valPerMember = members.map { it.getValidationPredictions(recordsChronological) }
        val targets = valPerMember.firstOrNull { it.second.isNotEmpty() }?.second ?: IntArray(0)

        if (targets.isEmpty()) {
            memberWeights = DoubleArray(members.size) { 1.0 / members.size }
            optimalTemperature = 1.0f
            ensembleValLogLoss = null
            ensembleValAccTenths = null
            return
        }

        val randomLl = ln(4.0)
        val memberLosses = DoubleArray(members.size) { mIdx ->
            val probsList = valPerMember[mIdx].first
            if (probsList.size != targets.size || probsList.isEmpty()) {
                randomLl + 0.25
            } else {
                var sum = 0.0
                for (i in targets.indices) {
                    sum += -ln(probsList[i][targets[i]].coerceIn(1e-6, 1.0))
                }
                sum / targets.size
            }
        }

        val minLoss = memberLosses.minOrNull() ?: randomLl
        val rawW = DoubleArray(members.size) { mIdx ->
            val loss = memberLosses[mIdx]
            // 若该成员样本外表现劣于随机基线，施加额外惩罚降权
            val penalty = if (loss > randomLl) (loss - randomLl) * 3.0 else 0.0
            exp(-((loss - minLoss) * 2.5 + penalty)).coerceAtLeast(0.02)
        }
        val wSum = rawW.sum().coerceAtLeast(1e-9)
        memberWeights = DoubleArray(members.size) { rawW[it] / wSum }

        // 温度系数网格搜索（最小化样本外集成 Log-Loss）
        val blendedVal = Array(targets.size) { i ->
            val d = DoubleArray(4)
            for (mIdx in members.indices) {
                val p = valPerMember[mIdx].first.getOrNull(i) ?: continue
                for (c in 0 until 4) d[c] += memberWeights[mIdx] * p[c]
            }
            d
        }

        val tempGrid = floatArrayOf(0.65f, 0.85f, 1.0f, 1.25f, 1.5f, 2.0f, 2.8f)
        var bestTemp = 1.0f
        var bestLl = Double.POSITIVE_INFINITY
        var bestHits = 0

        for (temp in tempGrid) {
            var llSum = 0.0
            var hits = 0
            for (i in targets.indices) {
                val cal = applyTemperature(blendedVal[i], temp.toDouble())
                llSum += -ln(cal[targets[i]].coerceIn(1e-6, 1.0))
                var bestC = 0
                for (c in 1 until 4) if (cal[c] > cal[bestC]) bestC = c
                if (bestC == targets[i]) hits++
            }
            val avgLl = llSum / targets.size
            if (avgLl < bestLl) {
                bestLl = avgLl
                bestTemp = temp
                bestHits = hits
            }
        }

        optimalTemperature = bestTemp
        ensembleValLogLoss = bestLl.toFloat()
        ensembleValAccTenths = ((bestHits.toDouble() / targets.size) * 1000.0).toInt().coerceIn(0, 1000)
    }

    fun predictWithEnsemble(recordsChronological: List<LadderRecord>): PredictionResult {
        val baseline = PredictionEngine.predict(recordsChronological)
        val valid = recordsChronological
            .sortedWith(compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo })
            .filter { it.outcome != null }
        if (valid.isEmpty()) return baseline

        val primarySnap = primaryBrain.getSnapshot()
        if (primarySnap.totalTrainedEpochs <= 0 && members.all { it.getSnapshot().totalTrainedEpochs <= 0 }) {
            return baseline
        }

        val ensembleDist = DoubleArray(4)
        var activeWeightSum = 0.0
        for (idx in members.indices) {
            val snap = members[idx].getSnapshot()
            if (snap.totalTrainedEpochs <= 0) continue
            val dist = members[idx].predictRawDistribution(valid)
            val w = memberWeights[idx]
            activeWeightSum += w
            for (c in 0 until 4) ensembleDist[c] += w * dist[c]
        }

        val neuralRaw = if (activeWeightSum > 1e-6) {
            DoubleArray(4) { ensembleDist[it] / activeWeightSum }
        } else {
            return baseline
        }

        val calibratedNeural = applyTemperature(neuralRaw, optimalTemperature.toDouble())

        // 与 8 统计子模型集成根据样本外 Log-Loss 进行二次安全融合
        val randomLl = ln(4.0).toFloat()
        val valEdge = ensembleValLogLoss?.let { (randomLl - it).coerceIn(-0.25f, 0.7f) } ?: 0f
        val maturity = ((primarySnap.totalTrainedEpochs.toDouble() / (primarySnap.totalTrainedEpochs + 8.0)) *
            (valid.size.toDouble() / (valid.size + 6.0))).coerceIn(0.35, 0.90)
        val neuralShare = (maturity + valEdge * 0.4).coerceIn(0.20, 0.90)

        val blended = DoubleArray(4) { c ->
            val baseP = baseline.probabilities[c].percentTenths / 1000.0
            neuralShare * calibratedNeural[c] + (1.0 - neuralShare) * baseP
        }

        val normalizedProbs = PredictionEngine.toNormalizedProbabilities(blended)
        val top = normalizedProbs.maxBy { it.percentTenths }
        lastPendingCode = top.outcome.code
        lastPendingIssue = baseline.nextIssueNo

        // 同步主脑的待评估记录，供实时抓屏后自评闭环使用
        primaryBrain.predictWithBrain(valid)

        return baseline.copy(
            probabilities = normalizedProbs,
            topPrediction = top,
            backtestHitRateTenths = ensembleValAccTenths ?: baseline.backtestHitRateTenths,
            backtestSampleCount = if (primarySnap.validationSampleCount > 0) primarySnap.validationSampleCount else baseline.backtestSampleCount
        )
    }

    fun getSnapshot(): EnsembleSnapshot {
        val stats = members.mapIndexed { idx, brain ->
            val s = brain.getSnapshot()
            EnsembleMemberStat(
                name = specs[idx].name,
                hiddenDim = specs[idx].hiddenDim,
                window = specs[idx].bpttWindow,
                parameterCount = brain.parameterCount,
                weightPercent = (memberWeights[idx] * 100.0).toInt().coerceIn(0, 100),
                valAccTenths = s.validationAccuracyTenths,
                valLogLoss = s.validationLogLoss
            )
        }
        return EnsembleSnapshot(
            primarySnapshot = primaryBrain.getSnapshot(),
            memberStats = stats,
            totalParameterCount = totalParameterCount,
            optimalTemperature = optimalTemperature,
            ensembleValLogLoss = ensembleValLogLoss,
            ensembleValAccTenths = ensembleValAccTenths,
            memberCount = members.size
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
            sb.append("version=1\n")
            sb.append("weights=").append(memberWeights.joinToString(",")).append('\n')
            sb.append("temp=").append(optimalTemperature).append('\n')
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
            if (parsedW != null && parsedW.size == specs.size) {
                val sum = parsedW.sum().coerceAtLeast(1e-9)
                memberWeights = DoubleArray(specs.size) { parsedW[it] / sum }
            }
            optimalTemperature = map["temp"]?.toFloatOrNull()?.coerceIn(0.35f, 4.0f) ?: 1.0f
            ensembleValLogLoss = map["valLl"]?.toFloatOrNull()
            ensembleValAccTenths = map["valAcc"]?.toIntOrNull()
        }
    }
}
