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
import android.os.IBinder
import android.os.Looper
import android.util.DisplayMetrics
import android.util.Log
import android.view.Display
import android.view.WindowManager
import androidx.core.app.NotificationCompat
import com.example.MainActivity
import com.example.R
import com.example.ai.LadderNeuralBrain
import com.example.data.LadderDatabase
import com.example.data.LadderRepository
import com.example.recognition.LocalScreenshotRecognizer
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.io.File
import kotlin.math.abs
import kotlin.math.max

data class LiveCaptureState(
    val isCapturing: Boolean = false,
    val statusText: String = "未开启实时读取",
    val sessionAddedCount: Int = 0,
    val lastCapturedIssue: String? = null,
    val lastCapturedTime: String? = null,
    val lastCapturedOutcome: String? = null,
    val isBlackFrameWarning: Boolean = false,
    val lastUpdateMillis: Long = 0L
)

/**
 * 遵守 Google Play 与 Android 14~17 规范的单应用实时屏幕读取与自主学习前台服务。
 * 使用系统原生 MediaProjection（用户手动在系统弹窗中选择“单个应用”或“整个屏幕”），
 * 无需无障碍权限（BIND_ACCESSIBILITY_SERVICE）、无需读取全部应用列表；
 * 若用户额外授予悬浮窗权限，则在实时抓取期间显示可拖动、可收起的悬浮预测窗。
 */
class ScreenCaptureService : Service() {

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val mainHandler = Handler(Looper.getMainLooper())

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var captureJob: Job? = null

    private lateinit var repository: LadderRepository
    private lateinit var recognizer: LocalScreenshotRecognizer
    private lateinit var neuralBrain: LadderNeuralBrain
    private lateinit var floatingOverlay: FloatingPredictionOverlay

    private var lastSignature: IntArray? = null
    private var blackFrameStreak = 0
    private var lastOcrTimeMillis = 0L
    @Volatile private var overlayDismissedByUser = false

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
        recognizer = LocalScreenshotRecognizer(applicationContext)
        neuralBrain = LadderNeuralBrain(File(applicationContext.filesDir, "neural_brain.json"))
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
        val initialNotification = buildNotification("正在实时读取所选应用…", 0, null)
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

        val projectionManager = getSystemService(MediaProjectionManager::class.java)
        val projection = runCatching {
            projectionManager.getMediaProjection(resultCode, data)
        }.getOrNull()

        if (projection == null) {
            stopCaptureAndSelf("无法启动屏幕共享会话")
            return
        }

        mediaProjection = projection
        // Android 14+ 要求：必须在 createVirtualDisplay 之前注册回调
        projection.registerCallback(projectionCallback, mainHandler)

        val (captureW, captureH, density) = computeCaptureGeometry()
        val reader = ImageReader.newInstance(captureW, captureH, PixelFormat.RGBA_8888, 2)
        imageReader = reader

        virtualDisplay = projection.createVirtualDisplay(
            "LadderLiveCapture",
            captureW,
            captureH,
            density,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader.surface,
            null,
            mainHandler
        )

        lastSignature = null
        blackFrameStreak = 0
        overlayDismissedByUser = false
        _state.value = LiveCaptureState(
            isCapturing = true,
            statusText = "正在实时监听所选应用画面…",
            lastUpdateMillis = System.currentTimeMillis()
        )

        refreshOverlayFromMemory("等待识别…")

        captureJob = serviceScope.launch {
            while (isActive) {
                delay(SAMPLE_INTERVAL_MS)
                processLatestFrame()
            }
        }
    }

    private fun refreshOverlayFromMemory(statusHint: String) {
        serviceScope.launch {
            if (overlayDismissedByUser) return@launch
            neuralBrain = LadderNeuralBrain(File(applicationContext.filesDir, "neural_brain.json"))
            val allSaved = runCatching { repository.allRecordsChronological.first() }.getOrDefault(emptyList())
            val pred = if (allSaved.isNotEmpty()) neuralBrain.predictWithBrain(allSaved) else null
            floatingOverlay.show(pred, neuralBrain.getSnapshot().level, statusHint)
        }
    }

    private suspend fun processLatestFrame() {
        val reader = imageReader ?: return
        val image = runCatching { reader.acquireLatestImage() }.getOrNull() ?: return
        var bitmap: Bitmap? = null
        try {
            val plane = image.planes.firstOrNull() ?: return
            val buffer = plane.buffer
            val pixelStride = plane.pixelStride
            val rowStride = plane.rowStride
            val rowPadding = rowStride - pixelStride * image.width
            val paddedWidth = image.width + rowPadding / pixelStride

            val rawBitmap = Bitmap.createBitmap(paddedWidth, image.height, Bitmap.Config.ARGB_8888)
            rawBitmap.copyPixelsFromBuffer(buffer)
            bitmap = if (paddedWidth != image.width) {
                val cropped = Bitmap.createBitmap(rawBitmap, 0, 0, image.width, image.height)
                rawBitmap.recycle()
                cropped
            } else {
                rawBitmap
            }
        } catch (e: Exception) {
            Log.w(TAG, "Frame copy failed", e)
            return
        } finally {
            runCatching { image.close() }
        }

        val frame = bitmap ?: return
        try {
            val avgLuma = computeAverageLuminance(frame)
            if (avgLuma < 3.0) {
                blackFrameStreak++
                if (blackFrameStreak >= 2) {
                    _state.update {
                        it.copy(
                            statusText = "当前画面为黑屏（目标应用可能开启了防截屏保护 FLAG_SECURE）",
                            isBlackFrameWarning = true,
                            lastUpdateMillis = System.currentTimeMillis()
                        )
                    }
                    updateNotification("检测到黑屏/防截屏保护，暂停识别", _state.value.sessionAddedCount, _state.value.lastCapturedIssue)
                }
                return
            }
            blackFrameStreak = 0

            val sig = computeFrameSignature(frame)
            if (lastSignature != null && signatureDiff(lastSignature!!, sig) < 2.8) {
                return
            }
            val nowMs = System.currentTimeMillis()
            if (nowMs - lastOcrTimeMillis < MIN_OCR_INTERVAL_MS) {
                return
            }
            lastSignature = sig
            lastOcrTimeMillis = nowMs

            val records = recognizer.parseBitmap(frame, "实时抓屏")
            if (records.isEmpty()) {
                _state.update {
                    it.copy(
                        isBlackFrameWarning = false,
                        statusText = "正在监听…未检测到开奖结果卡片（请停留在开奖结果列表页）"
                    )
                }
                return
            }

            val saveResult = repository.saveBatchDeduplicated(records)
            if (saveResult.addedCount > 0) {
                val allSaved = repository.allRecordsChronological.first()
                val latest = allSaved.maxWithOrNull(
                    compareBy<com.example.data.LadderRecord> { it.timestampMillis }
                        .thenBy { it.issueNo }
                )
                // 重新从磁盘读取最新神经权重后进行增量学习与自评
                neuralBrain = LadderNeuralBrain(File(applicationContext.filesDir, "neural_brain.json"))
                neuralBrain.evaluateIncomingLatest(latest)
                if (allSaved.size >= 2) {
                    neuralBrain.train(allSaved, epochs = 8)
                }
                val newPred = neuralBrain.predictWithBrain(allSaved)
                if (!overlayDismissedByUser) {
                    floatingOverlay.update(
                        prediction = newPred,
                        brainLevel = neuralBrain.getSnapshot().level,
                        statusHint = "已新增 ${saveResult.addedCount} 期"
                    )
                }

                val newTotalAdded = _state.value.sessionAddedCount + saveResult.addedCount
                val latestIssue = latest?.issueNo?.takeIf { it.isNotBlank() }
                val latestTime = latest?.dateTimeText
                val latestOutcome = latest?.outcome?.label
                val msg = "实时捕获新增 ${saveResult.addedCount} 期（本次累计 $newTotalAdded 期，已自动喂给 AI 学习）"

                _state.update {
                    it.copy(
                        statusText = msg,
                        sessionAddedCount = newTotalAdded,
                        lastCapturedIssue = latestIssue,
                        lastCapturedTime = latestTime,
                        lastCapturedOutcome = latestOutcome,
                        isBlackFrameWarning = false,
                        lastUpdateMillis = System.currentTimeMillis()
                    )
                }
                updateNotification("已自动学习 $newTotalAdded 期", newTotalAdded, latestIssue)
            } else {
                _state.update {
                    it.copy(
                        isBlackFrameWarning = false,
                        statusText = "正在实时监听（当前画面无新期号，等待下一期开奖…）"
                    )
                }
                if (!overlayDismissedByUser) {
                    refreshOverlayFromMemory("已同步当前最新预测")
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Frame processing failed", e)
        } finally {
            if (!frame.isRecycled) frame.recycle()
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
        val targetW = 900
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
        val grid = 12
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
                description = "显示正在读取所选应用画面的状态，并提供一键停止按钮"
            }
            nm.createNotificationChannel(channel)
        }
    }

    private fun buildNotification(statusLine: String, addedCount: Int, latestIssue: String?): Notification {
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

        val title = if (addedCount > 0 && latestIssue != null) {
            "梯子预测 · 实时学习（最新 No.$latestIssue）"
        } else {
            "梯子预测 · 实时屏幕读取中"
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

    private fun updateNotification(statusLine: String, addedCount: Int, latestIssue: String?) {
        val nm = getSystemService(NotificationManager::class.java)
        nm.notify(NOTIFICATION_ID, buildNotification(statusLine, addedCount, latestIssue))
    }

    private fun stopProjectionResources() {
        captureJob?.cancel()
        captureJob = null
        runCatching { virtualDisplay?.release() }
        virtualDisplay = null
        runCatching { imageReader?.close() }
        imageReader = null
        mediaProjection?.let { proj ->
            runCatching { proj.unregisterCallback(projectionCallback) }
            runCatching { proj.stop() }
        }
        mediaProjection = null
    }

    private fun stopCaptureAndSelf(reason: String) {
        stopProjectionResources()
        floatingOverlay.hide()
        _state.update {
            it.copy(
                isCapturing = false,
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
        runCatching { recognizer.close() }
        serviceScope.cancel()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    companion object {
        private const val TAG = "ScreenCaptureService"
        private const val CHANNEL_ID = "ladder_live_capture_channel"
        private const val NOTIFICATION_ID = 20261
        private const val SAMPLE_INTERVAL_MS = 300L
        private const val MIN_OCR_INTERVAL_MS = 800L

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
