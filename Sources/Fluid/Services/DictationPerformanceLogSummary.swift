enum DictationPerformanceLogSummary {
    static func line(
        asrMilliseconds: Int?,
        aiMilliseconds: Int?,
        readyMilliseconds: Int,
        outcome: String
    ) -> String {
        let asr = asrMilliseconds ?? -1
        let ai = aiMilliseconds ?? -1
        let measured = max(asr, 0) + max(ai, 0)
        let appOverhead = max(readyMilliseconds - measured, 0)
        let slowest: String
        if ai >= asr, ai >= appOverhead, ai >= 0 {
            slowest = "ai"
        } else if asr >= appOverhead, asr >= 0 {
            slowest = "asr"
        } else {
            slowest = "app_overhead"
        }
        return "DICTATION_SUMMARY asrMs=\(asr) aiMs=\(ai) "
            + "appOverheadMs=\(appOverhead) readyMs=\(readyMilliseconds) "
            + "slowest=\(slowest) outcome=\(outcome)"
    }
}
