package com.example.data

import java.util.Calendar

data class SanitizeResult(
    val accepted: List<LadderRecord>,
    val rejected: List<LadderRecord>,
    val duplicateCount: Int,
    val conflictCount: Int,
    val invalidCount: Int,
    val gapCount: Int
)

object RecordSanitizer {

    private const val EXPECTED_INTERVAL_MILLIS = 60_000L
    private const val MAX_ALLOWED_GAP_MILLIS = 30L * 60_000L

    fun normalizeIssueNo(raw: String): String {
        val normalized = raw.trim()
            .uppercase()
            .replace('O', '0')
            .replace('o', '0')
            .replace('I', '1')
            .replace('l', '1')
            .replace('|', '1')
            .replace('Z', '2')
            .replace('z', '2')
            .replace('S', '5')
            .replace('s', '5')
            .replace('G', '6')
            .replace('B', '8')
            .replace('q', '9')

        return normalized.filter { it.isDigit() }
    }

    fun isValidIssueNo(issueNo: String): Boolean {
        val digits = normalizeIssueNo(issueNo)
        return digits.length in 10..14 && digits.startsWith("20")
    }

    fun parseTimestampFromIssueNo(issueNo: String): Long? {
        val digits = normalizeIssueNo(issueNo)
        if (digits.length < 12 || !digits.startsWith("20")) return null

        val datePart = digits.take(8)
        val roundPart = digits.substring(8, 12).toIntOrNull() ?: return null
        if (roundPart <= 0) return null

        val year = datePart.substring(0, 4).toIntOrNull() ?: return null
        val month = datePart.substring(4, 6).toIntOrNull() ?: return null
        val day = datePart.substring(6, 8).toIntOrNull() ?: return null

        if (month !in 1..12 || day !in 1..31) return null

        return runCatching {
            val calendar = Calendar.getInstance()
            calendar.clear()
            calendar.set(year, month - 1, day, 0, 0, 0)
            calendar.timeInMillis + (roundPart - 1) * EXPECTED_INTERVAL_MILLIS
        }.getOrNull()
    }

    fun sanitize(
        incoming: List<LadderRecord>,
        nowMillis: Long = System.currentTimeMillis()
    ): SanitizeResult {
        val accepted = mutableListOf<LadderRecord>()
        val rejected = mutableListOf<LadderRecord>()

        var duplicateCount = 0
        var conflictCount = 0
        var invalidCount = 0
        var gapCount = 0

        val byIssue = LinkedHashMap<String, MutableList<LadderRecord>>()
        val noIssueRecords = mutableListOf<LadderRecord>()

        for (record in incoming) {
            if (record.outcome == null) {
                invalidCount++
                rejected.add(record)
                continue
            }

            val normalizedIssue = normalizeIssueNo(record.issueNo)
            val hasValidIssue = isValidIssueNo(normalizedIssue)

            val timestamp = when {
                record.timestampMillis > 0 -> record.timestampMillis
                hasValidIssue -> parseTimestampFromIssueNo(normalizedIssue)
                else -> null
            }

            if (timestamp == null || timestamp <= 0) {
                invalidCount++
                rejected.add(record)
                continue
            }

            if (timestamp > nowMillis + 5 * 60_000L) {
                invalidCount++
                rejected.add(record)
                continue
            }

            val fixed = record.copy(
                issueNo = if (hasValidIssue) normalizedIssue else record.issueNo,
                timestampMillis = timestamp,
                recordKey = if (hasValidIssue) "NO_$normalizedIssue" else record.recordKey
            )

            if (hasValidIssue) {
                byIssue.getOrPut(normalizedIssue) { mutableListOf() }.add(fixed)
            } else {
                noIssueRecords.add(fixed)
            }
        }

        for ((issueNo, records) in byIssue) {
            val distinctOutcomes = records.map { it.outcomeCode }.toSet()

            if (distinctOutcomes.size > 1) {
                conflictCount += records.size
                rejected.addAll(records)
                continue
            }

            if (records.size > 1) {
                duplicateCount += records.size - 1
            }

            val best = records
                .sortedWith(
                    compareByDescending<LadderRecord> {
                        it.dateTimeText.isNotBlank()
                    }.thenByDescending {
                        it.createdAtMillis
                    }
                )
                .first()

            accepted.add(best)
        }

        val byTimestamp = LinkedHashMap<Long, LadderRecord>()
        for (record in noIssueRecords) {
            val existing = byTimestamp[record.timestampMillis]
            if (existing == null) {
                byTimestamp[record.timestampMillis] = record
            } else {
                duplicateCount++
                if (existing.outcomeCode != record.outcomeCode) {
                    conflictCount++
                    rejected.add(record)
                }
            }
        }
        accepted.addAll(byTimestamp.values)

        val sorted = accepted.sortedWith(
            compareBy<LadderRecord> { it.timestampMillis }
                .thenBy { it.issueNo }
        )

        val finalAccepted = mutableListOf<LadderRecord>()
        var previous: LadderRecord? = null

        for (record in sorted) {
            val prev = previous

            if (prev != null) {
                val delta = record.timestampMillis - prev.timestampMillis

                if (delta > MAX_ALLOWED_GAP_MILLIS || delta < 0) {
                    gapCount++
                }

                val prevIssue = normalizeIssueNo(prev.issueNo)
                val currentIssue = normalizeIssueNo(record.issueNo)

                if (isValidIssueNo(prevIssue) && isValidIssueNo(currentIssue)) {
                    val prevNumber = prevIssue.toLongOrNull()
                    val currentNumber = currentIssue.toLongOrNull()

                    if (prevNumber != null && currentNumber != null) {
                        val expected = prevNumber + 1
                        if (currentNumber != expected) {
                            gapCount++
                        }
                    }
                }
            }

            finalAccepted.add(record)
            previous = record
        }

        return SanitizeResult(
            accepted = finalAccepted,
            rejected = rejected,
            duplicateCount = duplicateCount,
            conflictCount = conflictCount,
            invalidCount = invalidCount,
            gapCount = gapCount
        )
    }
}
