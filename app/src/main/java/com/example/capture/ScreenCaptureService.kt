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
import android.graphics.BitmapFactory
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
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.io.ByteArrayOutputStream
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

private data class RawFrame(
    val bitmap: Bitmap,
    val signature: IntArray
)

private data class EncodedFrame(
    val jpegBytes: ByteArray,
    val signature: IntArray
)

/**
 * 旗舰满载 60fps 滚动实时抓屏 4 级流水线（v3 极限性能版）：
 * - Stage 1（60fps 原生分辨率捕获）：最高 1440px 全清宽度 + ImageReader(maxImages=10)
 *   + acquireNextImage 逐帧排空，16ms 门控（最高 ~60fps），零等待静止画面。
 * - Stage 2（双线程高速压缩缓冲）：把原始帧即时压缩为高画质 JPEG(Q88) 存入最多 240 帧环形缓冲池
 *   （体积缩小 ~60 倍，可完整缓冲 >4 秒 60fps 极速甩屏而不触发 OOM）。
 * - Stage 3（多核最高 6 并发 OCR + 加强纵向去模糊）：动态 2~6 个独立 LocalScreenshotRecognizer
 *   并行解码解析，并仅在真正识别出记录后写入“已读签名”防漏帧。
 * - Stage 4（异步防抖 15 脑并行学习）：不阻塞抓屏与识别，实时刷新悬浮预测窗。
 */
class ScreenCaptureService : Service() {

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val mainHandler = Handler(Looper.getMainLooper())
    private var captureThread: HandlerThread? = null
    private var captureHandler: Handler? = null

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null

    private val encoderJobs = mutableListOf<Job>()
    private val workerJobs = mutableListOf<Job>()
    private var trainerJob: Job? = null

    private lateinit var repository: LadderRepository
    private val recognizers = mutableListOf<LocalScreenshotRecognizer>()
    private lateinit var ensembleManager: NeuralEnsembleManager
    private lateinit var floatingOverlay: FloatingPredictionOverlay

    private val rawLock = Any()
    private val rawHandoffQueue = ArrayDeque<RawFrame>()
    private var rawHandoffCapacity = 8
    private val rawAvailableSignal = Channel<Unit>(capacity = Channel.CONFLATED)

    private val encodedLock = Any()
    private val encodedRingQueue = ArrayDeque<EncodedFrame>()
    private var encodedQueueCapacity = 240
    private val encodedAvailableSignal = Channel<Unit>(capacity = Channel.CONFLATED)

    private val trainingSignal = Channel<Unit>(capacity = Channel.CONFLATED)

    private val processedFrames = AtomicInteger(0)
    private val sessionAddedCounter = AtomicInteger(0)
    private val pendingTrainNewCount = AtomicInteger(0)

    private val recentSigLock = Any()
    private val recentSuccessSignatures = ArrayDeque<IntArray>(MAX_RECENT_SIGS)
    @Volatile private var lastEnqueuedSignature: IntArray? = null
    @Volatile private var lastEnqueueTimeMillis = 0L
    @Volatile private var blackFrameStreak = 0
    @Volatile private var overlayDismissedByUser = false
    @Volatile private var lastEmptyNoticeMillis = 0L
    @Volatile private var isProjectionRunning = false
    @Volatile private var activeTargetWidth = 1440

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
        val workerCount = computeWorkerCount()
        repeat(workerCount) {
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

        val initialNotification = buildNotification("60fps 旗舰滚动引擎已启动…", 0, null, 0)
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

        val maxHeapMb = Runtime.getRuntime().maxMemory() / (1024L * 1024L)
        activeTargetWidth = when {
            maxHeapMb >= 512L -> 1440
            maxHeapMb >= 384L -> 1200
            else -> 1080
        }
        rawHandoffCapacity = when {
            maxHeapMb >= 512L -> 12
            maxHeapMb >= 384L -> 8
            else -> 6
        }
        encodedQueueCapacity = when {
            maxHeapMb >= 512L -> 500
            maxHeapMb >= 384L -> 280
            else -> 140
        }

        val thread = HandlerThread("LadderCapture120fpsThread").apply { start() }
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

        clearQueues()
        processedFrames.set(0)
        sessionAddedCounter.set(0)
        pendingTrainNewCount.set(0)
        lastEnqueuedSignature = null
        lastEnqueueTimeMillis = 0L
        synchronized(recentSigLock) { recentSuccessSignatures.clear() }
        blackFrameStreak = 0
        overlayDismissedByUser = false
        isProjectionRunning = true

        val (captureW, captureH, density) = computeCaptureGeometry(activeTargetWidth)
        val reader = runCatching {
            ImageReader.newInstance(captureW, captureH, PixelFormat.RGBA_8888, 12)
        }.getOrElse {
            runCatching {
                ImageReader.newInstance(captureW, captureH, PixelFormat.RGBA_8888, 10)
            }.getOrElse {
                ImageReader.newInstance(captureW, captureH, PixelFormat.RGBA_8888, 6)
            }
        }
        imageReader = reader

        reader.setOnImageAvailableListener({ r -> drainIncomingImages(r) }, handler)

        virtualDisplay = projection.createVirtualDisplay(
            "LadderLiveCapture120fps",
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
            statusText = "${captureW}px · 120fps 满血监听中（${encodedQueueCapacity} 帧缓冲 · ${recognizers.size} 并发 OCR）",
            lastUpdateMillis = System.currentTimeMillis()
        )

        refreshOverlayFromMemory("等待识别…")
        startPipelineWorkers()
    }

    private fun drainIncomingImages(reader: ImageReader) {
        if (!isProjectionRunning) return
        while (true) {
            val image = runCatching { reader.acquireNextImage() }.getOrNull() ?: break
            var copiedBitmap: Bitmap? = null
            var shouldSkip = false
            try {
                val nowMs = System.currentTimeMillis()
                if (nowMs - lastEnqueueTimeMillis < MIN_ENQUEUE_INTERVAL_MS) {
                    shouldSkip = true
                } else {
                    val plane = image.planes.firstOrNull()
                    if (plane == null) {
                        shouldSkip = true
                    } else {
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
                    }
                }
            } catch (e: Exception) {
                Log.w(TAG, "Frame copy failed", e)
            } finally {
                runCatching { image.close() }
            }

            if (shouldSkip || copiedBitmap == null) continue
            enqueueRawFrame(copiedBitmap)
        }
    }

    private fun enqueueRawFrame(frame: Bitmap) {
        val avgLuma = computeAverageLuminance(frame)
        if (avgLuma < 3.0) {
            frame.recycle()
            blackFrameStreak++
            if (blackFrameStreak >= 4) {
                _state.update {
                    it.copy(
                        statusText = "当前画面为黑屏（目标应用可能开启了防截屏保护 FLAG_SECURE）",
                        isBlackFrameWarning = true,
                        lastUpdateMillis = System.currentTimeMillis()
                    )
                }
                updateNotification("检测到黑屏/防截屏保护，暂停识别", sessionAddedCounter.get(), _state.value.lastCapturedIssue, 0)
            }
            return
        }
        blackFrameStreak = 0

        val sig = computeFrameSignature(frame)
        val prev = lastEnqueuedSignature
        if (prev != null && signatureDiff(prev, sig) < SCROLL_DIFF_THRESHOLD) {
            frame.recycle()
            return
        }

        // 仅跳过与“已成功解析出卡片”完全一致的回拉重复帧；模糊失败帧绝不污染去重表
        val matchesParsedScreen = synchronized(recentSigLock) {
            recentSuccessSignatures.any { signatureDiff(it, sig) < DUPLICATE_SIG_THRESHOLD }
        }
        if (matchesParsedScreen) {
            frame.recycle()
            return
        }

        lastEnqueuedSignature = sig
        lastEnqueueTimeMillis = System.currentTimeMillis()

        synchronized(rawLock) {
            while (rawHandoffQueue.size >= rawHandoffCapacity) {
                val dropped = rawHandoffQueue.removeFirst()
                if (!dropped.bitmap.isRecycled) dropped.bitmap.recycle()
            }
            rawHandoffQueue.addLast(RawFrame(frame, sig))
        }
        rawAvailableSignal.trySend(Unit)
    }

    private fun pollRawFrame(): Pair<RawFrame?, Int> {
        synchronized(rawLock) {
            val next = if (rawHandoffQueue.isNotEmpty()) rawHandoffQueue.removeFirst() else null
            return next to rawHandoffQueue.size
        }
    }

    private fun pollEncodedFrame(): Pair<EncodedFrame?, Int> {
        synchronized(encodedLock) {
            val next = if (encodedRingQueue.isNotEmpty()) encodedRingQueue.removeFirst() else null
            return next to encodedRingQueue.size
        }
    }

    private fun totalPendingCount(): Int {
        val rawN = synchronized(rawLock) { rawHandoffQueue.size }
        val encN = synchronized(encodedLock) { encodedRingQueue.size }
        return rawN + encN
    }

    private fun clearQueues() {
        synchronized(rawLock) {
            while (rawHandoffQueue.isNotEmpty()) {
                val f = rawHandoffQueue.removeFirst()
                if (!f.bitmap.isRecycled) f.bitmap.recycle()
            }
        }
        synchronized(encodedLock) {
            encodedRingQueue.clear()
        }
    }

    private fun startPipelineWorkers() {
        // Stage 2: 双并发高速 JPEG 压缩线程（瞬间释放原始 ARGB 内存，让缓冲池扩至 240 帧）
        encoderJobs.clear()
        repeat(ENCODER_WORKER_COUNT) {
            val job = serviceScope.launch {
                val baos = ByteArrayOutputStream(256 * 1024)
                while (isActive) {
                    val (rawItem, rawRem) = pollRawFrame()
                    if (rawItem == null) {
                        rawAvailableSignal.receive()
                        continue
                    }
                    if (rawRem > 0) {
                        rawAvailableSignal.trySend(Unit)
                    }
                    try {
                        baos.reset()
                        rawItem.bitmap.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, baos)
                        val bytes = baos.toByteArray()
                        val encPending: Int
                        synchronized(encodedLock) {
                            while (encodedRingQueue.size >= encodedQueueCapacity) {
                                encodedRingQueue.removeFirst()
                            }
                            encodedRingQueue.addLast(EncodedFrame(bytes, rawItem.signature))
                            encPending = encodedRingQueue.size
                        }
                        encodedAvailableSignal.trySend(Unit)
                        _state.update {
                            it.copy(
                                pendingFrameCount = encPending + rawRem,
                                isBlackFrameWarning = false
                            )
                        }
                    } catch (e: Exception) {
                        Log.w(TAG, "Frame encode failed", e)
                    } finally {
                        if (!rawItem.bitmap.isRecycled) rawItem.bitmap.recycle()
                    }
                }
            }
            encoderJobs.add(job)
        }

        // Stage 3: 多核动态 2~6 并发 OCR 消费者（加强纵向去模糊 + 形近数字容错）
        workerJobs.clear()
        recognizers.forEachIndexed { workerIdx, workerRecognizer ->
            val job = serviceScope.launch {
                while (isActive) {
                    val (item, encRem) = pollEncodedFrame()
                    if (item == null) {
                        encodedAvailableSignal.receive()
                        continue
                    }
                    if (encRem > 0) {
                        encodedAvailableSignal.trySend(Unit)
                    }
                    val bitmap = runCatching {
                        BitmapFactory.decodeByteArray(item.jpegBytes, 0, item.jpegBytes.size)
                    }.getOrNull() ?: continue
                    processDecodedFrame(workerIdx, workerRecognizer, bitmap, item.signature)
                }
            }
            workerJobs.add(job)
        }

        // Stage 4: 异步防抖 15 脑并行学习与悬浮预测窗刷新
        trainerJob = serviceScope.launch {
            while (isActive) {
                trainingSignal.receive()
                updateOverlayFast()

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
                        "AI 已消化学习 ${sessionAddedCounter.get()} 期",
                        sessionAddedCounter.get(),
                        latest?.issueNo?.takeIf { it.isNotBlank() },
                        totalPendingCount()
                    )
                }
            }
        }
    }

    private suspend fun processDecodedFrame(
        workerIdx: Int,
        workerRecognizer: LocalScreenshotRecognizer,
        frame: Bitmap,
        sig: IntArray
    ) {
        try {
            val records = workerRecognizer.parseBitmap(
                bitmap = frame,
                sourceTag = "实时抓屏",
                enableMotionRetry = true
            )
            val scanned = processedFrames.incrementAndGet()
            val remaining = totalPendingCount()
            if (records.isEmpty()) {
                val now = System.currentTimeMillis()
                if (now - lastEmptyNoticeMillis > 800L) {
                    lastEmptyNoticeMillis = now
                    _state.update {
                        it.copy(
                            pendingFrameCount = remaining,
                            processedFrameCount = scanned,
                            isBlackFrameWarning = false,
                            statusText = if (it.sessionAddedCount > 0) {
                                "60fps 滚动监听中（已扫 $scanned 帧 · 缓冲 $remaining 帧）"
                            } else {
                                "60fps 满载监听中…已启用加强纵向去模糊识别"
                            }
                        )
                    }
                }
                return
            }

            // 仅在真正成功识别出有效开奖记录后，才写入“已成功签名”缓存
            synchronized(recentSigLock) {
                if (recentSuccessSignatures.size >= MAX_RECENT_SIGS) {
                    recentSuccessSignatures.removeFirst()
                }
                recentSuccessSignatures.addLast(sig)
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
                        statusText = "60fps 捕获新增 ${saveResult.addedCount} 期（累计 $newTotalAdded 期 · 缓冲 $remaining 帧）",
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

    private suspend fun updateOverlayFast() {
        if (overlayDismissedByUser) return
        val allSaved = runCatching { repository.allRecordsChronological.first() }.getOrDefault(emptyList())
        if (allSaved.isEmpty()) return
        val pred = ensembleManager.predictWithEnsemble(allSaved)
        floatingOverlay.update(
            prediction = pred,
            brainLevel = ensembleManager.primaryBrain.getSnapshot().level,
            statusHint = "缓冲 ${totalPendingCount()} 帧"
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

    private fun computeWorkerCount(): Int {
        val cores = Runtime.getRuntime().availableProcessors()
        val maxHeapMb = Runtime.getRuntime().maxMemory() / (1024L * 1024L)
        return when {
            // 保留 1 核专供捕获线程与系统渲染，其余核心全部投入 OCR
            cores >= 8 && maxHeapMb >= 512L -> 7
            cores >= 6 -> 5
            cores >= 4 -> 3
            else -> 2
        }
    }

    private fun computeCaptureGeometry(targetWidth: Int): Triple<Int, Int, Int> {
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
        val scale = if (srcW > targetWidth) targetWidth.toFloat() / srcW else 1f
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
                description = "显示 60fps 旗舰滚动抓屏识别状态，并提供一键停止按钮"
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
            addedCount > 0 && latestIssue != null -> "梯子预测 · 60fps 学习（最新 No.$latestIssue）"
            pendingQueue > 0 -> "梯子预测 · 60fps 缓冲解析中（$pendingQueue 帧）"
            else -> "梯子预测 · 60fps 1440P 极速读取中"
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
        isProjectionRunning = false
        runCatching { imageReader?.setOnImageAvailableListener(null, null) }
        encoderJobs.forEach { it.cancel() }
        encoderJobs.clear()
        workerJobs.forEach { it.cancel() }
        workerJobs.clear()
        trainerJob?.cancel()
        trainerJob = null
        clearQueues()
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

        private const val ENCODER_WORKER_COUNT = 3
        private const val JPEG_QUALITY = 92
        private const val MIN_ENQUEUE_INTERVAL_MS = 8L    // 最高 ~120fps（跟随系统 VirtualDisplay 推送上限）
        private const val SCROLL_DIFF_THRESHOLD = 1.2     // 超灵敏 16×16 滑动差分阈值
        private const val DUPLICATE_SIG_THRESHOLD = 1.0   // 仅对“已成功解析”帧做精确去重
        private const val MAX_RECENT_SIGS = 32
        private const val TRAIN_DEBOUNCE_MS = 600L
        private const val TRAIN_BATCH_THRESHOLD = 20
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
