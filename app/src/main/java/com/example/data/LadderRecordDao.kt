package com.example.data

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

@Dao
interface LadderRecordDao {
    @Query("SELECT * FROM ladder_records ORDER BY timestampMillis ASC, issueNo ASC")
    fun observeAllChronological(): Flow<List<LadderRecord>>

    @Query("SELECT * FROM ladder_records ORDER BY timestampMillis ASC, issueNo ASC")
    suspend fun getAllChronologicalSnapshot(): List<LadderRecord>

    @Query("SELECT recordKey FROM ladder_records")
    suspend fun getAllKeys(): List<String>

    @Query("SELECT COUNT(*) FROM ladder_records")
    fun observeCount(): Flow<Int>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsertAll(records: List<LadderRecord>)

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsert(record: LadderRecord)

    @Query("DELETE FROM ladder_records WHERE recordKey = :recordKey")
    suspend fun deleteByKey(recordKey: String)

    @Query("DELETE FROM ladder_records")
    suspend fun deleteAll()
}
