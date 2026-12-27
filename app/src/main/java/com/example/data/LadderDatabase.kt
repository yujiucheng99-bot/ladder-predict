package com.example.data

import android.content.Context
import androidx.room.Database
import androidx.room.Room
import androidx.room.RoomDatabase

@Database(
    entities = [LadderRecord::class],
    version = 1,
    exportSchema = false
)
abstract class LadderDatabase : RoomDatabase() {
    abstract fun ladderRecordDao(): LadderRecordDao

    companion object {
        @Volatile
        private var INSTANCE: LadderDatabase? = null

        fun getInstance(context: Context): LadderDatabase {
            return INSTANCE ?: synchronized(this) {
                INSTANCE ?: Room.databaseBuilder(
                    context.applicationContext,
                    LadderDatabase::class.java,
                    "ladder_memory.db"
                )
                    .setJournalMode(JournalMode.WRITE_AHEAD_LOGGING)
                    .build()
                    .also { INSTANCE = it }
            }
        }
    }
}
