package com.example.data

import kotlinx.coroutines.flow.Flow

data class BatchSaveResult(
    val addedCount: Int,
    val duplicateCount: Int,
    val totalCount: Int,
    val rejectedCount: Int = 0,
    val conflictCount: Int = 0,
    val invalidCount: Int = 0,
    val gapCount: Int = 0
)

class LadderRepository(
    private val dao: LadderRecordDao
) {
    val allRecordsChronological: Flow<List<LadderRecord>> = dao.observeAllChronological()
    val recordCount: Flow<Int> = dao.observeCount()

    suspend fun saveBatchDeduplicated(incoming: List<LadderRecord>): BatchSaveResult {
        if (incoming.isEmpty()) {
            val existingCount = dao.getAllKeys().size
            return BatchSaveResult(
                addedCount = 0,
                duplicateCount = 0,
                totalCount = existingCount
            )
        }

        val sanitized = RecordSanitizer.sanitize(incoming)

        if (sanitized.accepted.isEmpty()) {
            val existingCount = dao.getAllKeys().size
            return BatchSaveResult(
                addedCount = 0,
                duplicateCount = 0,
                totalCount = existingCount,
                rejectedCount = sanitized.rejected.size,
                conflictCount = sanitized.conflictCount,
                invalidCount = sanitized.invalidCount,
                gapCount = sanitized.gapCount
            )
        }

        val uniqueIncoming = LinkedHashMap<String, LadderRecord>()
        for (record in sanitized.accepted) {
            uniqueIncoming[record.recordKey] = record
        }

        val existingKeys = dao.getAllKeys().toHashSet()
        var added = 0
        var duplicates = 0

        for (key in uniqueIncoming.keys) {
            if (existingKeys.contains(key)) {
                duplicates++
            } else {
                added++
            }
        }

        dao.upsertAll(uniqueIncoming.values.toList())

        val total = existingKeys.size + added

        return BatchSaveResult(
            addedCount = added,
            duplicateCount = duplicates,
            totalCount = total,
            rejectedCount = sanitized.rejected.size,
            conflictCount = sanitized.conflictCount,
            invalidCount = sanitized.invalidCount,
            gapCount = sanitized.gapCount
        )
    }

    suspend fun saveSingle(record: LadderRecord): Int {
        val result = RecordSanitizer.sanitize(listOf(record))
        val accepted = result.accepted.firstOrNull() ?: return dao.getAllKeys().size
        dao.upsert(accepted)
        return dao.getAllKeys().size
    }

    suspend fun deleteRecord(recordKey: String) {
        dao.deleteByKey(recordKey)
    }

    suspend fun clearAll() {
        dao.deleteAll()
    }
}
