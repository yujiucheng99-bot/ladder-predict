package com.example.capture

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.LinearLayout
import android.widget.TextView
import com.example.data.LadderOutcome
import com.example.domain.PredictionResult
import kotlin.math.abs

/**
 * 纯白极简可拖动悬浮预测窗（仅在用户开启实时屏幕读取且授予悬浮窗权限时显示）。
 * 使用 FLAG_NOT_FOCUSABLE 不抢占输入焦点、不遮挡游戏点击，
 * 放在屏幕右侧靠上位置，避开左侧开奖彩球识别区。
 */
class FloatingPredictionOverlay(
    private val context: Context,
    private val onUserDismissed: (() -> Unit)? = null
) {

    private val mainHandler = Handler(Looper.getMainLooper())
    private val windowManager = context.getSystemService(WindowManager::class.java)
    private val prefs = context.getSharedPreferences("floating_overlay_prefs", Context.MODE_PRIVATE)

    private var rootView: View? = null
    private var params: WindowManager.LayoutParams? = null
    private var isCollapsed = false

    private var expandedBox: LinearLayout? = null
    private var collapsedBadge: TextView? = null
    private var titleText: TextView? = null
    private var subText: TextView? = null
    private var breakdownText: TextView? = null
    private var attrText: TextView? = null
    private var badgeDot: View? = null

    private var lastPrediction: PredictionResult? = null
    private var lastLevel: Int = 1
    private var lastStatusHint: String = "等待识别…"

    fun show(initialPrediction: PredictionResult?, brainLevel: Int, statusHint: String) {
        mainHandler.post {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M && !Settings.canDrawOverlays(context)) {
                return@post
            }
            lastPrediction = initialPrediction
            lastLevel = brainLevel
            lastStatusHint = statusHint

            if (rootView == null) {
                createOverlayView()
            }
            renderState()
        }
    }

    fun update(prediction: PredictionResult?, brainLevel: Int, statusHint: String) {
        mainHandler.post {
            lastPrediction = prediction
            lastLevel = brainLevel
            lastStatusHint = statusHint
            if (rootView != null) {
                renderState()
            }
        }
    }

    fun hide() {
        mainHandler.post {
            val v = rootView ?: return@post
            runCatching { windowManager.removeView(v) }
            rootView = null
            params = null
            expandedBox = null
            collapsedBadge = null
            titleText = null
            subText = null
            breakdownText = null
            attrText = null
            badgeDot = null
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun createOverlayView() {
        val density = context.resources.displayMetrics.density
        fun dp(v: Int): Int = (v * density).toInt()

        val container = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            background = GradientDrawable().apply {
                setColor(Color.parseColor("#FAFFFFFF"))
                cornerRadius = dp(16).toFloat()
                setStroke(dp(1), Color.parseColor("#DDE3EE"))
            }
            elevation = dp(6).toFloat()
            setPadding(dp(12), dp(8), dp(12), dp(8))
        }

        // 折叠态极简圆胶囊
        val mini = TextView(context).apply {
            text = "AI"
            setTextColor(Color.parseColor("#1D4ED8"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            visibility = View.GONE
            setPadding(dp(8), dp(6), dp(8), dp(6))
            contentDescription = "展开悬浮预测窗"
            setOnClickListener {
                isCollapsed = false
                renderState()
            }
        }

        val expanded = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
        }

        val topRow = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        val dot = View(context).apply {
            layoutParams = LinearLayout.LayoutParams(dp(10), dp(10)).apply {
                rightMargin = dp(6)
            }
            background = GradientDrawable().apply {
                shape = GradientDrawable.OVAL
                setColor(Color.parseColor("#2563EB"))
            }
        }

        val mainLabel = TextView(context).apply {
            setTextColor(Color.parseColor("#111827"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            typeface = Typeface.DEFAULT_BOLD
            text = "准备就绪"
        }

        val foldBtn = TextView(context).apply {
            text = "收起"
            setTextColor(Color.parseColor("#6B7280"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
            setPadding(dp(10), dp(6), dp(6), dp(6))
            contentDescription = "收起悬浮预测窗"
            setOnClickListener {
                isCollapsed = true
                renderState()
            }
        }

        val closeBtn = TextView(context).apply {
            text = "×"
            setTextColor(Color.parseColor("#6B7280"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            typeface = Typeface.DEFAULT_BOLD
            setPadding(dp(8), dp(4), dp(2), dp(4))
            contentDescription = "关闭悬浮预测窗"
            setOnClickListener {
                onUserDismissed?.invoke()
                hide()
            }
        }

        topRow.addView(dot)
        topRow.addView(mainLabel, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        topRow.addView(foldBtn)
        topRow.addView(closeBtn)

        val sub = TextView(context).apply {
            setTextColor(Color.parseColor("#4B5563"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
            setPadding(0, dp(3), 0, 0)
            text = lastStatusHint
        }

        val breakdown = TextView(context).apply {
            setTextColor(Color.parseColor("#6B7280"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 9.5f)
            setPadding(0, dp(3), 0, 0)
        }

        val attrSummary = TextView(context).apply {
            setTextColor(Color.parseColor("#374151"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 9.5f)
            setPadding(0, dp(2), 0, 0)
            visibility = View.GONE
        }

        expanded.addView(topRow)
        expanded.addView(sub)
        expanded.addView(breakdown)
        expanded.addView(attrSummary)

        container.addView(mini)
        container.addView(expanded)

        val overlayType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else {
            @Suppress("DEPRECATION")
            WindowManager.LayoutParams.TYPE_PHONE
        }

        val savedX = prefs.getInt("overlay_x", dp(12)).coerceAtLeast(0)
        val savedY = prefs.getInt("overlay_y", dp(160)).coerceAtLeast(dp(40))

        val lp = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            overlayType,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.END
            x = savedX
            y = savedY
        }

        // 支持手指拖动悬浮窗位置并记住上次摆放坐标
        var initialX = 0
        var initialY = 0
        var touchX = 0f
        var touchY = 0f
        var dragging = false

        container.setOnTouchListener { _, event ->
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    initialX = lp.x
                    initialY = lp.y
                    touchX = event.rawX
                    touchY = event.rawY
                    dragging = false
                    false
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = (touchX - event.rawX).toInt()
                    val dy = (event.rawY - touchY).toInt()
                    if (abs(dx) > 6 || abs(dy) > 6) {
                        dragging = true
                        lp.x = (initialX + dx).coerceAtLeast(0)
                        lp.y = (initialY + dy).coerceAtLeast(dp(40))
                        runCatching { windowManager.updateViewLayout(container, lp) }
                    }
                    dragging
                }
                MotionEvent.ACTION_UP -> {
                    if (dragging) {
                        prefs.edit().putInt("overlay_x", lp.x).putInt("overlay_y", lp.y).apply()
                    }
                    dragging
                }
                else -> false
            }
        }

        runCatching {
            windowManager.addView(container, lp)
            rootView = container
            params = lp
            expandedBox = expanded
            collapsedBadge = mini
            titleText = mainLabel
            subText = sub
            breakdownText = breakdown
            attrText = attrSummary
            badgeDot = dot
        }
    }

    private fun renderState() {
        val pred = lastPrediction
        val isBlueTop = pred?.topPrediction?.outcome?.isBlue ?: true
        val dotColor = if (isBlueTop) Color.parseColor("#2563EB") else Color.parseColor("#DC2626")

        if (isCollapsed) {
            expandedBox?.visibility = View.GONE
            collapsedBadge?.apply {
                visibility = View.VISIBLE
                text = if (pred != null && pred.totalRecords > 0) {
                    "${pred.topPrediction.outcome.label} ${pred.topPrediction.formattedPercent}"
                } else {
                    "AI Lv.$lastLevel"
                }
                setTextColor(dotColor)
            }
            return
        }

        collapsedBadge?.visibility = View.GONE
        expandedBox?.visibility = View.VISIBLE

        (badgeDot?.background as? GradientDrawable)?.setColor(dotColor)

        if (pred == null || pred.totalRecords == 0) {
            titleText?.text = "AI Lv.$lastLevel 等待数据"
            subText?.text = lastStatusHint
            breakdownText?.text = ""
            breakdownText?.visibility = View.GONE
            attrText?.visibility = View.GONE
            return
        }

        val top = pred.topPrediction
        titleText?.text = "预测：${top.outcome.label} ${top.formattedPercent}"
        titleText?.setTextColor(dotColor)

        val refParts = buildList {
            pred.nextIssueNo?.let { add("下期 ${it.takeLast(4)}") }
            pred.nextDateTimeText?.let { add(it.takeLast(8).take(5)) }
            add("Lv.$lastLevel")
            add("记${pred.totalRecords}期")
        }
        subText?.text = refParts.joinToString(" · ")

        val miniRow = pred.probabilities.joinToString("  ") { item ->
            val shortName = when (item.outcome) {
                LadderOutcome.BLUE_3 -> "蓝3"
                LadderOutcome.RED_3 -> "红3"
                LadderOutcome.BLUE_4 -> "蓝4"
                LadderOutcome.RED_4 -> "红4"
            }
            "$shortName ${item.formattedPercent}"
        }
        breakdownText?.text = miniRow
        breakdownText?.visibility = View.VISIBLE

        val bluePct = pred.probabilities.filter { it.outcome.isBlue }.sumOf { it.percentTenths }
        val threePct = pred.probabilities.filter { it.outcome.ladderCount == 3 }.sumOf { it.percentTenths }
        val colorLabel = if (bluePct >= 500) "单 ${(bluePct / 10.0)}%" else "双 ${((1000 - bluePct) / 10.0)}%"
        val ladderLabel = if (threePct >= 500) "3梯 ${(threePct / 10.0)}%" else "4梯 ${((1000 - threePct) / 10.0)}%"
        val edge = top.percentTenths - 250
        val confHint = when {
            edge >= 100 -> "偏强信号"
            edge >= 50 -> "轻度偏向"
            else -> "接近随机"
        }
        attrText?.text = "$colorLabel · $ladderLabel · $confHint"
        attrText?.visibility = View.VISIBLE
    }
}
