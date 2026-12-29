package com.example.capture

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Looper
import android.util.DisplayMetrics
import android.util.Log
import android.view.Display
import android.view.WindowManager
import androidx.core.app.NotificationCompat
import com.example.MainActivity
import com.example.R
import com.example.ai.NeuralEnsembleManager
import com.example.data.LadderDatabase
import com.example.data.LadderRecord
import com.example.data.LadderRepository
import com.example.recognition.LocalScreenshotRecognizer
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs
import kotlin.math.max

data class LiveCaptureState(
    val isCapturing: Boolean = false,
    val statusText: String = "未开启实时读取",
    val sessionAddedCount: Int = 0,
    val pendingFrameCount: Int = 0,
    val processedFrameCount: Int = 0,
    val lastCapturedIssue: String? = null,
    val lastCapturedTime: String? = null,
    val lastCapturedOutcome: String? = null,
    val isBlackFrameWarning: Boolean = false,
    val lastUpdateMillis: Long = 0L
)

/**
 * 高速防漏帧 3 级流水线实时屏幕读取服务（遵守 Android 14~17 与 Google Play 规范）：
 * - Stage 1（独立捕获线程 + 事件监听）：ImageReader(maxImages=4) + OnImageAvailableListener，
 *   以 ~11fps 捕获滑动关键帧（16×16 感知差分 + 最低 90ms 门控），绝不阻塞等待 OCR 或训练。
 * - Stage 2（双并发 OCR 消费队列）：有界缓冲队列（最高 28 帧）+ 2 个独立 LocalScreenshotRecognizer
 *   并发解析，去掉原 800ms 硬冷却，快速翻页时也能逐帧吃进并自动去重写入记忆库。
 * - Stage 3（异步防抖 AI 训练与悬浮窗更新）：新记录先毫秒级刷新预测与悬浮窗，
 *   后台防抖批处理触发 15 脑并行增量学习，彻底避免训练卡住抓屏。
 */
class ScreenCaptureService : Service() {

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val mainHandler = Handler(Looper.getMainLooper())
    private var captureThread: HandlerThread? = null
    private var captureHandler: Handler? = null

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null

    private val workerJobs = mutableListOf<Job>()
    private var trainerJob: Job? = null

    private lateinit var repository: LadderRepository
    private val recognizers = mutableListOf<LocalScreenshotRecognizer>()
    private lateinit var ensembleManager: NeuralEnsembleManager
    private lateinit var floatingOverlay: FloatingPredictionOverlay

    private var frameQueue: Channel<Bitmap>? = null
    private val trainingSignal = Channel<Unit>(capacity = Channel.CONFLATED)

    private val queuedFrames = AtomicInteger(0)
    private val processedFrames = AtomicInteger(0)
    private val sessionAddedCounter = AtomicInteger(0)
    private val pendingTrainNewCount = AtomicInteger(0)

    private val recentSigLock = Any()
    private val recentSignatures = ArrayDeque<IntArray>(MAX_RECENT_SIGS)
    @Volatile private var lastEnqueuedSignature: IntArray? = null
    @Volatile private var lastEnqueueTimeMillis = 0L
    @Volatile private var blackFrameStreak = 0
    @Volatile private var overlayDismissedByUser = false
    @Volatile private var lastEmptyNoticeMillis = 0L

    private val projectionCallback = object : MediaProjection.Callback() {
        override fun onStop() {
            Log.i(TAG, "MediaProjection stopped by system/user")
            stopCaptureAndSelf("已停止实时读取")
        }
    }

    override fun onCreate() {
        super.onCreate()
        val db = LadderDatabase.getInstance(applicationContext)
        repository = LadderRepository(db.ladderRecordDao())
        repeat(OCR_WORKER_COUNT) {
            recognizers.add(LocalScreenshotRecognizer(applicationContext))
        }
        ensembleManager = NeuralEnsembleManager(applicationContext.filesDir)
        floatingOverlay = FloatingPredictionOverlay(
            context = applicationContext,
            onUserDismissed = { overlayDismissedByUser = true }
        )
        ensureNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopCaptureAndSelf("已停止实时读取")
                return START_NOT_STICKY
            }
            ACTION_REFRESH_OVERLAY -> {
                if (_state.value.isCapturing) {
                    overlayDismissedByUser = false
                    refreshOverlayFromMemory("实时预测已就绪")
                }
                return START_NOT_STICKY
            }
        }

        val resultCode = intent?.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED)
            ?: Activity.RESULT_CANCELED
        val resultData: Intent? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent?.getParcelableExtra(EXTRA_RESULT_DATA, Intent::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent?.getParcelableExtra(EXTRA_RESULT_DATA)
        }

        if (resultCode != Activity.RESULT_OK || resultData == null) {
            stopCaptureAndSelf("未获得屏幕共享授权")
            return START_NOT_STICKY
        }

        // Android 14+ 要求：必须在 getMediaProjection 之前先进入 mediaProjection 前台服务状态
        val initialNotification = buildNotification("高速防漏帧引擎已启动…", 0, null, 0)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                NOTIFICATION_ID,
                initialNotification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
            )
        } else {
            startForeground(NOTIFICATION_ID, initialNotification)
        }

        startProjection(resultCode, resultData)
        return START_NOT_STICKY
    }

    private fun startProjection(resultCode: Int, data: Intent) {
        stopProjectionResources()

        val thread = HandlerThread("LadderCaptureThread").apply { start() }
        captureThread = thread
        val handler = Handler(thread.looper)
        captureHandler = handler

        val projectionManager = getSystemService(MediaProjectionManager::class.java)
        val projection = runCatching {
            projectionManager.getMediaProjection(resultCode, data)
        }.getOrNull()

        if (projection == null) {
            stopCaptureAndSelf("无法启动屏幕共享会话")
            return
        }

        mediaProjection = projection
        projection.registerCallback(projectionCallback, handler)

        val queueCap = computeAdaptiveQueueCapacity()
        val queue = Channel<Bitmap>(
            capacity = queueCap,
            onBufferOverflow = BufferOverflow.DROP_OLDEST,
            onUndeliveredElement = { dropped ->
                queuedFrames.decrementAndGet().coerceAtLeast(0)
                if (!dropped.isRecycled) dropped.recycle()
            }
        )
        frameQueue = queue

        queuedFrames.set(0)
        processedFrames.set(0)
        sessionAddedCounter.set(0)
        pendingTrainNewCount.set(0)
        lastEnqueuedSignature = null
        lastEnqueueTimeMillis = 0L
        synchronized(recentSigLock) { recentSignatures.clear() }
        blackFrameStreak = 0
        overlayDismissedByUser = false

        val (captureW, captureH, density) = computeCaptureGeometry()
        val reader = ImageReader.newInstance(captureW, captureH, PixelFormat.RGBA_8888, 4)
        imageReader = reader

        // 事件驱动：目标应用一有新渲染帧立即触发快速差分与入队，不丢滑动中间帧
        reader.setOnImageAvailableListener({ r -> onNewImageAvailable(r, queue) }, handler)

        virtualDisplay = projection.createVirtualDisplay(
            "LadderLiveCapture",
            captureW,
            captureH,
            density,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader.surface,
            null,
            handler
        )

        _state.value = LiveCaptureState(
            isCapturing = true,
            statusText = "高速防漏帧监听中（可快速翻页，自动排队全量识别）…",
            lastUpdateMillis = System.currentTimeMillis()
        )

        refreshOverlayFromMemory("等待识别…")
        startPipelineWorkers(queue)
    }

    private fun onNewImageAvailable(reader: ImageReader, queue: Channel<Bitmap>) {
        val image = runCatching { reader.acquireLatestImage() }.getOrNull() ?: return
        var copiedBitmap: Bitmap? = null
        try {
            val nowMs = System.currentTimeMillis()
            // 极速门控：最多 ~11 fps 采样关键帧，避免静止动画空转
            if (nowMs - lastEnqueueTimeMillis < MIN_ENQUEUE_INTERVAL_MS) {
                return
            }
            val plane = image.planes.firstOrNull() ?: return
            val buffer = plane.buffer
            val pixelStride = plane.pixelStride
            val rowStride = plane.rowStride
            val rowPadding = rowStride - pixelStride * image.width
            val paddedWidth = image.width + rowPadding / pixelStride

            val raw = Bitmap.createBitmap(paddedWidth, image.height, Bitmap.Config.ARGB_8888)
            raw.copyPixelsFromBuffer(buffer)
            copiedBitmap = if (paddedWidth != image.width) {
                val cropped = Bitmap.createBitmap(raw, 0, 0, image.width, image.height)
                raw.recycle()
                cropped
            } else {
                raw
            }
        } catch (e: Exception) {
            Log.w(TAG, "Frame copy failed", e)
            return
        } finally {
            runCatching { image.close() }
        }

        val frame = copiedBitmap ?: return
        val avgLuma = computeAverageLuminance(frame)
        if (avgLuma < 3.0) {
            frame.recycle()
            blackFrameStreak++
            if (blackFrameStreak >= 3) {
                _state.update {
                    it.copy(
                        statusText = "当前画面为黑屏（目标应用可能开启了防截屏保护 FLAG_SECURE）",
                        isBlackFrameWarning = true,
                        lastUpdateMillis = System.currentTimeMillis()
                    )
                }
                updateNotification("检测到黑屏/防截屏保护，暂停识别", _state.value.sessionAddedCount, _state.value.lastCapturedIssue, 0)
            }
            return
        }
        blackFrameStreak = 0

        val sig = computeFrameSignature(frame)
        val prev = lastEnqueuedSignature
        // 灵敏的 16×16 差分阈值（1.9），轻微滑动即可捕获下一批卡片
        if (prev != null && signatureDiff(prev, sig) < SCROLL_DIFF_THRESHOLD) {
            frame.recycle()
            return
        }

        // 与最近刚处理的几帧完全相同（用户略微上下回拉）则跳过，节省队列容量
        val isRecentRepeat = synchronized(recentSigLock) {
            recentSignatures.any { signatureDiff(it, sig) < DUPLICATE_SIG_THRESHOLD }
        }
        if (isRecentRepeat) {
            frame.recycle()
            return
        }

        lastEnqueuedSignature = sig
        lastEnqueueTimeMillis = System.currentTimeMillis()
        synchronized(recentSigLock) {
            if (recentSignatures.size >= MAX_RECENT_SIGS) recentSignatures.removeFirst()
            recentSignatures.addLast(sig)
        }

        val sent = queue.trySend(frame)
        if (sent.isSuccess) {
            val qCount = queuedFrames.incrementAndGet()
            _state.update {
                it.copy(
                    pendingFrameCount = qCount,
                    isBlackFrameWarning = false
                )
            }
        } else {
            if (!frame.isRecycled) frame.recycle()
        }
    }

    private fun startPipelineWorkers(queue: Channel<Bitmap>) {
        // Stage 2: 双并发 OCR 消费者（零人工冷却，全速排空滑动帧队列）
        workerJobs.clear()
        recognizers.forEachIndexed { workerIdx, workerRecognizer ->
            val job = serviceScope.launch {
                for (frame in queue) {
                    val remaining = queuedFrames.decrementAndGet().coerceAtLeast(0)
                    try {
                        val records = workerRecognizer.parseBitmap(frame, "实时抓屏")
                        val scanned = processedFrames.incrementAndGet()
                        if (records.isEmpty()) {
                            val now = System.currentTimeMillis()
                            if (now - lastEmptyNoticeMillis > 1200L) {
                                lastEmptyNoticeMillis = now
                                _state.update {
                                    it.copy(
                                        pendingFrameCount = remaining,
                                        processedFrameCount = scanned,
                                        isBlackFrameWarning = false,
                                        statusText = if (it.sessionAddedCount > 0) {
                                            "高速监听中（已扫 $scanned 帧 · 待解析 $remaining 帧）"
                                        } else {
                                            "高速监听中…未检测到开奖卡片（请停留在开奖结果页）"
                                        }
                                    )
                                }
                            }
                            continue
                        }

                        val saveResult = repository.saveBatchDeduplicated(records)
                        if (saveResult.addedCount > 0) {
                            val newTotalAdded = sessionAddedCounter.addAndGet(saveResult.addedCount)
                            val latest = records.maxWithOrNull(
                                compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo }
                            )
                            val latestIssue = latest?.issueNo?.takeIf { it.isNotBlank() }
                            val latestTime = latest?.dateTimeText
                            val latestOutcome = latest?.outcome?.label

                            val accumulated = pendingTrainNewCount.addAndGet(saveResult.addedCount)
                            trainingSignal.trySend(Unit)

                            _state.update {
                                it.copy(
                                    statusText = "高速捕获新增 ${saveResult.addedCount} 期（累计 $newTotalAdded 期 · 队列 $remaining 帧）",
                                    sessionAddedCount = newTotalAdded,
                                    pendingFrameCount = remaining,
                                    processedFrameCount = scanned,
                                    lastCapturedIssue = latestIssue,
                                    lastCapturedTime = latestTime,
                                    lastCapturedOutcome = latestOutcome,
                                    isBlackFrameWarning = false,
                                    lastUpdateMillis = System.currentTimeMillis()
                                )
                            }
                            if (accumulated >= 12 || remaining == 0) {
                                updateNotification("已自动捕获 $newTotalAdded 期", newTotalAdded, latestIssue, remaining)
                            }
                        } else {
                            _state.update {
                                it.copy(
                                    pendingFrameCount = remaining,
                                    processedFrameCount = scanned,
                                    isBlackFrameWarning = false
                                )
                            }
                        }
                    } catch (e: Exception) {
                        Log.w(TAG, "OCR worker #$workerIdx failed", e)
                    } finally {
                        if (!frame.isRecycled) frame.recycle()
                    }
                }
            }
            workerJobs.add(job)
        }

        // Stage 3: 异步防抖训练与悬浮窗实时刷新器（绝不阻塞抓屏或 OCR）
        trainerJob = serviceScope.launch {
            while (isActive) {
                trainingSignal.receive()
                // 先即时刷新悬浮窗预测，用户翻页时零延迟看到最新数字
                updateOverlayFast()

                // 若用户仍在快速连续翻页，短暂合并一批数据后再统一训练，避免反复 IO
                var waited = 0L
                while (waited < TRAIN_DEBOUNCE_MS && pendingTrainNewCount.get() < TRAIN_BATCH_THRESHOLD) {
                    delay(120L)
                    waited += 120L
                }
                val batchAdded = pendingTrainNewCount.getAndSet(0)
                if (batchAdded <= 0) continue

                val allSaved = runCatching { repository.allRecordsChronological.first() }.getOrDefault(emptyList())
                if (allSaved.size >= 2) {
                    ensembleManager.reloadAllFromDisk()
                    val latest = allSaved.maxWithOrNull(
                        compareBy<LadderRecord> { it.timestampMillis }.thenBy { it.issueNo }
                    )
                    ensembleManager.evaluateIncomingLatest(latest)
                    // 轻量 4 轮并行增量微调，不拖慢前台滑动
                    ensembleManager.trainAllParallel(allSaved, epochs = LIVE_TRAIN_EPOCHS)
                    val pred = ensembleManager.predictWithEnsemble(allSaved)
                    if (!overlayDismissedByUser) {
                        floatingOverlay.update(
                            prediction = pred,
                            brainLevel = ensembleManager.primaryBrain.getSnapshot().level,
                            statusHint = "已学习 +${batchAdded} 期"
                        )
                    }
                    updateNotification(
                        "AI 已消化学习 ${_state.value.sessionAddedCount} 期",
                        _state.value.sessionAddedCount,
                        latest?.issueNo?.takeIf { it.isNotBlank() },
                        queuedFrames.get().coerceAtLeast(0)
                    )
                }
            }
        }
    }

    private suspend fun updateOverlayFast() {
        if (overlayDismissedByUser) return
        val allSaved = runCatching { repository.allRecordsChronological.first() }.getOrDefault(emptyList())
        if (allSaved.isEmpty()) return
        val pred = ensembleManager.predictWithEnsemble(allSaved)
        floatingOverlay.update(
            prediction = pred,
            brainLevel = ensembleManager.primaryBrain.getSnapshot().level,
            statusHint = "排队解析 ${queuedFrames.get().coerceAtLeast(0)} 帧"
        )
    }

    private fun refreshOverlayFromMemory(statusHint: String) {
        serviceScope.launch {
            if (overlayDismissedByUser) return@launch
            ensembleManager.reloadAllFromDisk()
            val allSaved = runCatching { repository.allRecordsChronological.first() }.getOrDefault(emptyList())
            val pred = if (allSaved.isNotEmpty()) ensembleManager.predictWithEnsemble(allSaved) else null
            floatingOverlay.show(pred, ensembleManager.primaryBrain.getSnapshot().level, statusHint)
        }
    }

    private fun computeAdaptiveQueueCapacity(): Int {
        val maxHeapMb = Runtime.getRuntime().maxMemory() / (1024L * 1024L)
        return when {
            maxHeapMb >= 512L -> 28
            maxHeapMb >= 256L -> 20
            else -> 12
        }
    }

    private fun computeCaptureGeometry(): Triple<Int, Int, Int> {
        val wm = getSystemService(WindowManager::class.java)
        val (srcW, srcH, density) = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val bounds = wm.currentWindowMetrics.bounds
            val dm = resources.displayMetrics
            Triple(bounds.width().coerceAtLeast(360), bounds.height().coerceAtLeast(640), dm.densityDpi)
        } else {
            val dm = DisplayMetrics()
            val displayManager = getSystemService(DisplayManager::class.java)
            @Suppress("DEPRECATION")
            displayManager.getDisplay(Display.DEFAULT_DISPLAY)?.getRealMetrics(dm)
            Triple(dm.widthPixels.coerceAtLeast(360), dm.heightPixels.coerceAtLeast(640), dm.densityDpi.coerceAtLeast(160))
        }
        val targetW = 860
        val scale = if (srcW > targetW) targetW.toFloat() / srcW else 1f
        val dstW = max(2, ((srcW * scale).toInt() / 2) * 2)
        val dstH = max(2, ((srcH * scale).toInt() / 2) * 2)
        return Triple(dstW, dstH, density)
    }

    private fun computeAverageLuminance(bitmap: Bitmap): Double {
        val grid = 10
        var sum = 0L
        var count = 0
        for (gy in 0 until grid) {
            val y = ((gy + 0.5f) / grid * bitmap.height).toInt().coerceIn(0, bitmap.height - 1)
            for (gx in 0 until grid) {
                val x = ((gx + 0.5f) / grid * bitmap.width).toInt().coerceIn(0, bitmap.width - 1)
                val p = bitmap.getPixel(x, y)
                sum += (Color.red(p) * 3 + Color.green(p) * 4 + Color.blue(p)) / 8
                count++
            }
        }
        return if (count > 0) sum.toDouble() / count else 0.0
    }

    private fun computeFrameSignature(bitmap: Bitmap): IntArray {
        val grid = 16
        val sig = IntArray(grid * grid)
        var idx = 0
        for (gy in 0 until grid) {
            val y = ((gy + 0.5f) / grid * bitmap.height).toInt().coerceIn(0, bitmap.height - 1)
            for (gx in 0 until grid) {
                val x = ((gx + 0.5f) / grid * bitmap.width).toInt().coerceIn(0, bitmap.width - 1)
                val p = bitmap.getPixel(x, y)
                sig[idx++] = (Color.red(p) * 3 + Color.green(p) * 4 + Color.blue(p)) / 8
            }
        }
        return sig
    }

    private fun signatureDiff(a: IntArray, b: IntArray): Double {
        if (a.size != b.size || a.isEmpty()) return 255.0
        var sum = 0L
        for (i in a.indices) sum += abs(a[i] - b[i])
        return sum.toDouble() / a.size
    }

    private fun ensureNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val nm = getSystemService(NotificationManager::class.java)
            val channel = NotificationChannel(
                CHANNEL_ID,
                "实时屏幕数据学习",
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = "显示高速防漏帧读取状态，并提供一键停止按钮"
            }
            nm.createNotificationChannel(channel)
        }
    }

    private fun buildNotification(
        statusLine: String,
        addedCount: Int,
        latestIssue: String?,
        pendingQueue: Int
    ): Notification {
        val openAppIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java).apply {
                flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
            },
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val stopIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, ScreenCaptureService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val title = when {
            addedCount > 0 && latestIssue != null -> "梯子预测 · 高速学习（最新 No.$latestIssue）"
            pendingQueue > 0 -> "梯子预测 · 高速队列解析中（$pendingQueue 帧）"
            else -> "梯子预测 · 高速防漏帧读取中"
        }

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle(title)
            .setContentText(statusLine)
            .setOngoing(true)
            .setContentIntent(openAppIntent)
            .addAction(0, "停止读取", stopIntent)
            .build()
    }

    private fun updateNotification(statusLine: String, addedCount: Int, latestIssue: String?, pendingQueue: Int) {
        val nm = getSystemService(NotificationManager::class.java)
        nm.notify(NOTIFICATION_ID, buildNotification(statusLine, addedCount, latestIssue, pendingQueue))
    }

    private fun stopProjectionResources() {
        runCatching { imageReader?.setOnImageAvailableListener(null, null) }
        frameQueue?.close()
        frameQueue = null
        workerJobs.forEach { it.cancel() }
        workerJobs.clear()
        trainerJob?.cancel()
        trainerJob = null
        runCatching { virtualDisplay?.release() }
        virtualDisplay = null
        runCatching { imageReader?.close() }
        imageReader = null
        mediaProjection?.let { proj ->
            runCatching { proj.unregisterCallback(projectionCallback) }
            runCatching { proj.stop() }
        }
        mediaProjection = null
        captureThread?.quitSafely()
        captureThread = null
        captureHandler = null
        queuedFrames.set(0)
    }

    private fun stopCaptureAndSelf(reason: String) {
        stopProjectionResources()
        floatingOverlay.hide()
        _state.update {
            it.copy(
                isCapturing = false,
                pendingFrameCount = 0,
                statusText = reason,
                lastUpdateMillis = System.currentTimeMillis()
            )
        }
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        stopProjectionResources()
        if (::floatingOverlay.isInitialized) {
            floatingOverlay.hide()
        }
        recognizers.forEach { runCatching { it.close() } }
        recognizers.clear()
        serviceScope.cancel()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    companion object {
        private const val TAG = "ScreenCaptureService"
        private const val CHANNEL_ID = "ladder_live_capture_channel"
        private const val NOTIFICATION_ID = 20261

        private const val OCR_WORKER_COUNT = 2
        private const val MIN_ENQUEUE_INTERVAL_MS = 90L   // 最高 ~11fps 关键帧采样
        private const val SCROLL_DIFF_THRESHOLD = 1.9     // 灵敏 16×16 滚动触发阈值
        private const val DUPLICATE_SIG_THRESHOLD = 1.2   // 避免上下微晃重复入队
        private const val MAX_RECENT_SIGS = 8
        private const val TRAIN_DEBOUNCE_MS = 600L        // 翻页停顿 0.6s 统一微调 AI
        private const val TRAIN_BATCH_THRESHOLD = 20      // 持续翻页满 20 期也立即微调一批
        private const val LIVE_TRAIN_EPOCHS = 4

        const val ACTION_START = "com.example.capture.START"
        const val ACTION_STOP = "com.example.capture.STOP"
        const val ACTION_REFRESH_OVERLAY = "com.example.capture.REFRESH_OVERLAY"
        const val EXTRA_RESULT_CODE = "extra_result_code"
        const val EXTRA_RESULT_DATA = "extra_result_data"

        private val _state = MutableStateFlow(LiveCaptureState())
        val state: StateFlow<LiveCaptureState> = _state.asStateFlow()

        fun start(context: Context, resultCode: Int, resultData: Intent) {
            val intent = Intent(context, ScreenCaptureService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_RESULT_CODE, resultCode)
                putExtra(EXTRA_RESULT_DATA, resultData)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                context.startForegroundService(intent)
            } else {
                context.startService(intent)
            }
        }

        fun refreshOverlay(context: Context) {
            if (!_state.value.isCapturing) return
            val intent = Intent(context, ScreenCaptureService::class.java).apply {
                action = ACTION_REFRESH_OVERLAY
            }
            runCatching { context.startService(intent) }
        }

        fun stop(context: Context) {
            val intent = Intent(context, ScreenCaptureService::class.java).apply {
                action = ACTION_STOP
            }
            runCatching { context.startService(intent) }
        }
    }
}
