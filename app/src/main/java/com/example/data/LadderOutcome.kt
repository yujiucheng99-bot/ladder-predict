package com.example.data

/**
 * 梯子游戏四种开奖组合，严格对应规则说明截图中的图形定义：
 * - 组合一：起点左(左上角黑3) + 梯子3条 + 终点双(红双) => 红三
 * - 组合二：起点左(左上角黑4) + 梯子4条 + 终点单(蓝单) => 蓝四
 * - 组合三：起点右(右上角黑3) + 梯子3条 + 终点单(蓝单) => 蓝三
 * - 组合四：起点右(右上角黑4) + 梯子4条 + 终点双(红双) => 红四
 */
enum class LadderOutcome(
    val code: String,
    val label: String,
    val centerChar: String,
    val ladderCount: Int,
    val isBlue: Boolean,
    val isBadgeOnLeft: Boolean
) {
    BLUE_3(
        code = "BLUE_3",
        label = "蓝三",
        centerChar = "单",
        ladderCount = 3,
        isBlue = true,
        isBadgeOnLeft = false
    ),
    RED_3(
        code = "RED_3",
        label = "红三",
        centerChar = "双",
        ladderCount = 3,
        isBlue = false,
        isBadgeOnLeft = true
    ),
    BLUE_4(
        code = "BLUE_4",
        label = "蓝四",
        centerChar = "单",
        ladderCount = 4,
        isBlue = true,
        isBadgeOnLeft = true
    ),
    RED_4(
        code = "RED_4",
        label = "红四",
        centerChar = "双",
        ladderCount = 4,
        isBlue = false,
        isBadgeOnLeft = false
    );

    companion object {
        fun fromCode(code: String): LadderOutcome? = entries.firstOrNull { it.code == code }

        /**
         * 依据球体颜色与黑色角标相对位置确定唯一图形组合。
         * 根据规则截图：红双配左3/右4，蓝单配右3/左4。
         */
        fun fromGeometry(isBlue: Boolean, isBadgeOnLeft: Boolean): LadderOutcome = when {
            isBlue && !isBadgeOnLeft -> BLUE_3
            !isBlue && isBadgeOnLeft -> RED_3
            isBlue && isBadgeOnLeft -> BLUE_4
            else -> RED_4
        }

        /**
         * 依据球体颜色与识别出的角标数字(3或4)确定唯一图形组合。
         */
        fun fromColorAndNumber(isBlue: Boolean, number: Int): LadderOutcome? = when {
            isBlue && number == 3 -> BLUE_3
            !isBlue && number == 3 -> RED_3
            isBlue && number == 4 -> BLUE_4
            !isBlue && number == 4 -> RED_4
            else -> null
        }
    }
}
