package com.example.data

import androidx.room.Entity
import androidx.room.Index
import androidx.room.PrimaryKey

@Entity(
    tableName = "ladder_records",
    indices = [
        Index(value = ["timestampMillis"]),
        Index(value = ["issueNo"])
    ]
)
data class LadderRecord(
    @PrimaryKey
    val recordKey: String,
    val issueNo: String,
    val dateTimeText: String,
    val timestampMillis: Long,
    val outcomeCode: String,
    val sourceTag: String,
    val createdAtMillis: Long = System.currentTimeMillis()
) {
    val outcome: LadderOutcome?
        get() = LadderOutcome.fromCode(outcomeCode)
}
