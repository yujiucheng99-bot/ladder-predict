package com.example.data

import kotlinx.coroutines.flow.Flow

data class BatchSaveResult(
    val addedCount: Int,
    val duplicateCount: Int,
    val totalCount: Int
)

class LadderRepository(
    private val dao: LadderRecordDao
) {
    val allRecordsChronological: Flow<List<LadderRecord>> = dao.observeAllChronological()
    val recordCount: Flow<Int> = dao.observeCount()

    suspend fun saveBatchDeduplicated(incoming: List<LadderRecord>): BatchSaveResult {
        if (incoming.isEmpty()) {
            val existingCount = dao.getAllKeys().size
            return BatchSaveResult(addedCount = 0, duplicateCount = 0, totalCount = existingCount)
        }

        // 先对本批内部按 recordKey 去重，保留时间/期号更完整的一条
        val uniqueIncoming = LinkedHashMap<String, LadderRecord>()
        for (record in incoming) {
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
            totalCount = total
        )
    }

    suspend fun saveSingle(record: LadderRecord): Int {
        dao.upsert(record)
        return dao.getAllKeys().size
    }

    suspend fun deleteRecord(recordKey: String) {
        dao.deleteByKey(recordKey)
    }

    suspend fun clearAll() {
        dao.deleteAll()
    }
}
