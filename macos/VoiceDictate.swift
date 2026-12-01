// VoiceDictate — macOS 菜单栏语音输入客户端（配合 voice-asr 使用）
// 特性：深邃黑曜石磨砂玻璃胶囊 HUD + 边说边显示实时纠偏字幕 + 内置原生暗黑设置窗口 + 自定义快捷键（切换 / 按住说话）
import Cocoa
import SwiftUI
import AVFoundation
import WebKit
import QuartzCore
import ApplicationServices

// MARK: - 配置读取

func infoString(_ key: String, default fallback: String) -> String {
    if let val = Bundle.main.object(forInfoDictionaryKey: key) as? String,
       !val.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
        return val
    }
    return fallback
}

let voiceAsrHost = infoString("VoiceAsrHost", default: "127.0.0.1")
let voiceAsrPort = infoString("VoiceAsrPort", default: "8765")
let voiceAsrRoot = infoString("VoiceAsrRoot", default: "\(NSHomeDirectory())/tools/voice-asr")
let launchAgentLabel = infoString("VoiceAsrLaunchAgent", default: "com.voice-asr.server")

let serverBase = "http://\(voiceAsrHost):\(voiceAsrPort)"
let transcribeURL = URL(string: "\(serverBase)/v1/audio/transcriptions")!
let healthURL = URL(string: "\(serverBase)/health")!
let configURL = URL(string: "\(serverBase)/api/config")!
let uiURL = URL(string: "\(serverBase)/ui/")!
let startServerScript = "\(voiceAsrRoot)/macos/start-server.sh"

// MARK: - 悬浮胶囊 HUD v2

// MARK: - 基础样式

enum HUDPosition { case bottomFloating, topIsland }

enum HUDPhase: Equatable { case recording, transcribing, done }

enum HUDStyle {
    static let ink = Color(red: 0.93, green: 0.95, blue: 1.0)
    static let obsidian = Color(red: 0.030, green: 0.033, blue: 0.042)
    static let confirm = Color(red: 0.70, green: 0.94, blue: 0.83)
    static let warn = Color(red: 1.0, green: 0.78, blue: 0.35)

    static let morph = Animation.spring(duration: 0.50, bounce: 0.16)
    static let appear = Animation.spring(duration: 0.52, bounce: 0.22)
    static let disappear = Animation.spring(duration: 0.40, bounce: 0.0)
    static let captionLayout = Animation.spring(duration: 0.34, bounce: 0.0)

    /// 胶囊尺寸：约为 v1（148×34）的一半长度，比例 ≈ 2.5:1
    static func capsuleSize(_ phase: HUDPhase, visible: Bool, warning: Bool) -> (CGFloat?, CGFloat) {
        guard visible else { return (30, 26) }
        switch phase {
        case .recording:    return (76, 30)
        case .transcribing: return (52, 28)
        case .done:         return (warning ? nil : 44, 28)
        }
    }

    // 字幕排版：15pt / 行距 4.5 / 最多 3 行，正文 0.95、待定 0.58 不透明度
    static let captionFontSize: CGFloat = 15
    static let captionLineSpacing: CGFloat = 4.5
    static let captionMaxLines = 3
    static let committedAlpha = 0.95
    static let tentativeAlpha = 0.58
    static var captionLineHeight: CGFloat = {
        let f = NSFont(name: "PingFangSC-Regular", size: captionFontSize) ?? NSFont.systemFont(ofSize: captionFontSize)
        return ceil(f.ascender - f.descender + f.leading)
    }()
    static var captionMaxTextHeight: CGFloat {
        CGFloat(captionMaxLines) * captionLineHeight + CGFloat(captionMaxLines - 1) * captionLineSpacing
    }
}

/// 两遍识别策略：第一遍分段流式只用于显示；第二遍终稿
/// ≤ 30s 整段重解（质量最好，约 2–4s）；> 30s 分段拼接 + 只重解最后一段（约 1.5s，避免 5s+ 等待）
enum FinalPolicy {
    static let fullPassMaxSeconds = 30.0
    static func useFullPass(seconds: Double) -> Bool { seconds <= fullPassMaxSeconds }
}

enum HUDLevelMapper {
    static let floorDB = -60.0, ceilDB = -14.0, gamma = 0.62
    static func normalized(dBFS: Double) -> Double {
        pow(min(1.0, max(0.0, (dBFS - floorDB) / (ceilDB - floorDB))), gamma)
    }
}

// MARK: - 流式纠偏：文本归一化

/// 比较时忽略标点与空白、大小写；标点永远不参与「是否一致」的判断
struct NormText {
    var chars: [Character] = []   // 原文
    var keys: [String] = []       // 非标点字符的比较键
    var rawIdx: [Int] = []        // keys[i] 在 chars 中的位置

    init(_ s: String) {
        chars = Array(s)
        for (i, c) in chars.enumerated() where !NormText.isPunct(c) {
            keys.append(String(c).lowercased())
            rawIdx.append(i)
        }
    }

    static func isPunct(_ c: Character) -> Bool {
        c.isWhitespace || c.isPunctuation || c.isSymbol
    }
}

// MARK: - 流式纠偏：LocalAgreement-2 稳定器

/// 与 whisper-streaming 相同的 LocalAgreement-2 策略：
/// - 连续两次假设（忽略标点）一致的前缀 → 锁定（committed），之后绝不回退、绝不重排
/// - 已锁定区域若模型改了字：只有「等长替换」且连续两次给出同一替换，才原地换字（不改变排版）
/// - 已锁定区域之后的部分为待定（tentative），每次随最新假设原地更新；尾部标点始终待定
final class LocalAgreementStabilizer {
    private(set) var committed: [Character] = []
    private var cKeys: [String] = []
    private var cKeyPos: [Int] = []
    private(set) var tentative: [Character] = []
    private var prevHyp: NormText?
    private var prevProposals: [Int: Character] = [:]

    /// 返回 hKeys 中与已锁定 keys 对齐的结束位置 j，以及等长替换位置
    private func align(_ h: [String]) -> (Int, [(Int, Int)]) {
        let c = cKeys.count
        if c == 0 { return (0, []) }
        var l = 0
        while l < c && l < h.count && cKeys[l] == h[l] { l += 1 }
        if l == c { return (c, []) }
        let band = 4
        let maxJ = min(h.count, c + band)
        if maxJ < max(0, c - band) { return (h.count, []) }
        // 编辑距离 DP：cKeys vs h[0..<j]
        var prev = Array(0...maxJ)
        var cur = [Int](repeating: 0, count: maxJ + 1)
        for i in 1...c {
            cur[0] = i
            if maxJ > 0 {
                for j in 1...maxJ {
                    let sub = prev[j - 1] + (cKeys[i - 1] == h[j - 1] ? 0 : 1)
                    cur[j] = min(sub, prev[j] + 1, cur[j - 1] + 1)
                }
            }
            swap(&prev, &cur)
        }
        var best = min(c, maxJ), bestD = Int.max
        for j in max(0, c - band)...maxJ {
            let d = prev[j]
            if d < bestD || (d == bestD && abs(j - c) < abs(best - c)) { best = j; bestD = d }
        }
        var subs: [(Int, Int)] = []
        if best == c {
            var ham = 0
            for k in 0..<c where cKeys[k] != h[k] { ham += 1; subs.append((k, k)) }
            if ham != bestD || ham > max(1, c / 6) { subs = [] }
        }
        return (best, subs)
    }

    /// 喂入一次完整假设；forceCommit 用于段落封存/终稿：全部锁定
    func feed(_ hypothesis: String, forceCommit: Bool = false) {
        let hyp = hypothesis.trimmingCharacters(in: .whitespacesAndNewlines)
        if hyp.isEmpty {
            if forceCommit { tentative = [] }
            return
        }
        let h = NormText(hyp)
        let (j, subs) = align(h.keys)

        // 1) 已锁定区域的等长替换：需连续两次一致才原地换字
        var proposals: [Int: Character] = [:]
        for (k, hk) in subs { proposals[k] = h.chars[h.rawIdx[hk]] }
        for (k, ch) in proposals where forceCommit || prevProposals[k] == ch {
            committed[cKeyPos[k]] = ch
            cKeys[k] = String(ch).lowercased()
        }
        prevProposals = proposals.filter { k, ch in committed[cKeyPos[k]] != ch }

        // 2) 当前假设在已锁定区之后的尾巴
        let tailStart = j == 0 ? 0 : h.rawIdx[j - 1] + 1
        let tailKeyCount = h.keys.count - j

        // 3) LocalAgreement：与上一假设的尾巴求一致前缀
        var agree = 0
        if forceCommit {
            agree = tailKeyCount
        } else if let p = prevHyp {
            let (pj, _) = align(p.keys)
            let pTail = p.keys.count > pj ? Array(p.keys[pj...]) : []
            while agree < tailKeyCount && agree < pTail.count && h.keys[j + agree] == pTail[agree] { agree += 1 }
        }

        var tentStart = tailStart
        if forceCommit || agree > 0 {
            let endRaw = forceCommit ? h.chars.count - 1 : h.rawIdx[j + agree - 1]
            if tailStart <= endRaw {
                for i in tailStart...endRaw {
                    let ch = h.chars[i]
                    committed.append(ch)
                    if !NormText.isPunct(ch) {
                        cKeys.append(String(ch).lowercased())
                        cKeyPos.append(committed.count - 1)
                    }
                }
            }
            tentStart = endRaw + 1
        }
        tentative = tentStart < h.chars.count ? Array(h.chars[tentStart...]) : []
        if forceCommit { tentative = [] }
        prevHyp = h
    }
}

// MARK: - 流式会话：VAD 切段 + 调度 + 拼接

enum DecodeResult { case text(String), busy, failed }

final class SegState {
    let start: Int
    var forcedStart = false        // 由「超长强制切」产生：拼接时与上一段做重叠去重
    var end: Int?
    var voicedFrames = 0
    var finalized = false
    var lastDecodedEnd = 0
    var failures = 0
    let stab = LocalAgreementStabilizer()
    init(start: Int) { self.start = start; lastDecodedEnd = start }
}

/// 只对「当前段」做草稿推理：段长 ≤ 8s，推理耗时恒定约 0.5–1.5s，不随整句变长而变慢。
/// 停顿 ≥ 0.42s 即封存当前段（再整段解码一次、全部锁定），新段从停顿后开始。
final class StreamingSession {
    static let sr = 16000
    static let frame = 480                       // 30ms
    private(set) var samples: [Int16] = []
    private(set) var segments: [SegState] = [SegState(start: 0)]
    private var frameCursor = 0
    private var frameDB: [Float] = []
    private var noise = -65.0
    private var silenceRun = 0
    private var voicedRun = 0
    private var lastVoicedEnd = 0
    private var inFlight = false
    private var lastFinish = 0.0
    private(set) var finishing = false
    private var sealLast = false
    private var finishedNotified = false

    private let decode: (ArraySlice<Int16>, @escaping (DecodeResult) -> Void) -> Void
    var onDisplay: (([(String, Bool)]) -> Void)?
    var onAllFinalized: ((String) -> Void)?
    var log: ((String) -> Void)?

    init(decode: @escaping (ArraySlice<Int16>, @escaping (DecodeResult) -> Void) -> Void) {
        self.decode = decode
    }

    /// 最近一帧电平（dBFS），用于胶囊声波
    var lastFrameDB: Double { Double(frameDB.last ?? -90) }

    func append(_ new: ArraySlice<Int16>) {
        guard !finishing else { return }
        samples.append(contentsOf: new)
        processFrames()
        pump()
    }

    /// sealLast = false：终稿将整段重解，等在途请求结束即交棒；
    /// sealLast = true ：长录音，只封存（重解）最后一段，用分段拼接作终稿
    func finish(sealLast: Bool = false) {
        guard !finishing else { return }
        processFrames()
        self.sealLast = sealLast
        finishing = true
        if let cur = segments.last, cur.end == nil { cur.end = samples.count }
        pump()
    }

    private func processFrames() {
        let f = Self.frame
        while frameCursor + f <= samples.count {
            var acc = 0.0
            for i in frameCursor..<(frameCursor + f) { let v = Double(samples[i]); acc += v * v }
            let rms = sqrt(acc / Double(f)) / 32768.0
            let db = max(-90.0, 20 * log10(max(rms, 1e-9)))
            frameDB.append(Float(db))
            // 自适应底噪：快降慢升
            if db < noise { noise = noise * 0.85 + db * 0.15 } else { noise = min(-35, noise + 0.03) }
            let threshold = max(noise + 10, -55)
            let voiced = db > threshold
            let cur = segments.last!
            frameCursor += f
            if voiced {
                voicedRun += 1
                silenceRun = 0
                lastVoicedEnd = frameCursor
                // 需要连续 ≥ 3 帧（90ms）才计入有效人声，防止零星按键/环境杂音累加触发识别
                if voicedRun == 3 {
                    cur.voicedFrames += 3
                } else if voicedRun > 3 {
                    cur.voicedFrames += 1
                }
            } else {
                voicedRun = 0
                silenceRun += 1
            }

            if cur.voicedFrames >= 15 && silenceRun >= 14 {
                seal(at: min(frameCursor, lastVoicedEnd + Self.sr / 5))
            } else if frameCursor - cur.start > 8 * Self.sr && cur.voicedFrames > 0 {
                // 超长无停顿：在最近 4s 内能量最低处强制切
                let lo = max(cur.start / f + 1, (frameCursor - 4 * Self.sr) / f)
                let hi = (frameCursor - Self.sr * 3 / 10) / f
                var best = hi, bestDB: Float = .greatestFiniteMagnitude
                if lo < hi { for k in lo..<hi where frameDB[k] < bestDB { bestDB = frameDB[k]; best = k } }
                seal(at: best * f + f / 2)
                segments.last?.forcedStart = true
                // 切点之后已经说出的语音归入新段
                if let nxt = segments.last {
                    nxt.voicedFrames = (best + 1..<(frameCursor / f)).filter { Double(frameDB[$0]) > threshold }.count
                }
            }
        }
    }

    private func seal(at p: Int) {
        guard let cur = segments.last, cur.end == nil, p > cur.start else { return }
        cur.end = p
        let next = SegState(start: p)
        // 封存点之后已处理的帧里若有语音，计入新段
        segments.append(next)
        log?(String(format: "seal segment %.2f–%.2fs", Double(cur.start) / Double(Self.sr), Double(p) / Double(Self.sr)))
    }

    func pump() {
        guard !inFlight else { return }
        // 停止录音后若终稿会整段重解，就不再封存最后一段，等在途请求结束即交棒
        if finishing && !sealLast {
            if !finishedNotified {
                finishedNotified = true
                onAllFinalized?(stitchedText())
            }
            return
        }
        // 1) 优先封存已结束的段
        if let seg = segments.first(where: { $0.end != nil && !$0.finalized }) {
            if seg.voicedFrames < 8 {
                seg.stab.feed("", forceCommit: true)
                seg.finalized = true
                emit()
                pump()
                return
            }
            request(seg, range: seg.start..<seg.end!, force: true)
            return
        }
        if finishing {
            if !finishedNotified {
                finishedNotified = true
                onAllFinalized?(stitchedText())
            }
            return
        }
        // 2) 当前段草稿
        guard let cur = segments.last, cur.end == nil else { return }
        let now = CACurrentMediaTime()
        guard now - lastFinish >= 0.22 else {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.23) { [weak self] in self?.pump() }
            return
        }
        guard cur.voicedFrames >= 10, samples.count - cur.lastDecodedEnd >= Self.sr * 3 / 10 else { return }
        request(cur, range: cur.start..<samples.count, force: false)
    }

    private func request(_ seg: SegState, range: Range<Int>, force: Bool) {
        inFlight = true
        let t0 = CACurrentMediaTime()
        decode(samples[range]) { [weak self] result in
            DispatchQueue.main.async {
                guard let self else { return }
                self.inFlight = false
                self.lastFinish = CACurrentMediaTime()
                let secs = Double(range.count) / Double(Self.sr)
                switch result {
                case .text(let s):
                    seg.lastDecodedEnd = range.upperBound
                    self.log?(String(format: "%@ %.1fs seg -> %.0f ms: %@", force ? "[seal]" : "[draft]", secs,
                                     (self.lastFinish - t0) * 1000, s))
                    if force {
                        seg.stab.feed(s, forceCommit: true)
                        seg.finalized = true
                    } else if seg.end == nil {
                        // 段在请求途中被封存：这次草稿可能覆盖到封存点之后（下一句开头），丢弃，等封存解码
                        seg.stab.feed(s)
                    }
                case .busy, .failed:
                    if force {
                        seg.failures += 1
                        if seg.failures >= 4 {
                            seg.stab.feed(String(seg.stab.committed + seg.stab.tentative), forceCommit: true)
                            seg.finalized = true
                        }
                    }
                }
                self.emit()
                if case .text = result { self.pump() } else {
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) { [weak self] in self?.pump() }
                }
            }
        }
    }

    private static func needsSpace(_ a: Character?, _ b: Character?) -> Bool {
        guard let a, let b else { return false }
        return a.isASCII && (a.isLetter || a.isNumber) && b.isASCII && (b.isLetter || b.isNumber)
    }

    /// 强制切段处的重叠去重：上一段末尾与本段开头相同的 ≥2 个字（忽略标点）只保留一份
    private static func overlapChars(prev: String, next: String) -> Int {
        let p = NormText(prev).keys, n = NormText(next)
        var best = 0
        if min(p.count, n.keys.count) >= 2 {
            for k in stride(from: min(12, p.count, n.keys.count), through: 2, by: -1)
            where Array(p.suffix(k)) == Array(n.keys.prefix(k)) { best = k; break }
        }
        guard best > 0 else { return 0 }
        return n.rawIdx[best - 1] + 1
    }

    func pieces() -> [(String, Bool)] {
        var out: [(String, Bool)] = []
        var last: Character?
        var prevText = ""
        for seg in segments {
            var c = String(seg.stab.committed), t = String(seg.stab.tentative)
            if seg.forcedStart {
                var drop = Self.overlapChars(prev: prevText, next: c + t)
                let dc = min(drop, c.count)
                c = String(c.dropFirst(dc)); drop -= dc
                t = String(t.dropFirst(min(drop, t.count)))
            }
            prevText = String(seg.stab.committed + seg.stab.tentative)
            for (s, isC) in [(c, true), (t, seg.finalized)] where !s.isEmpty {
                if Self.needsSpace(last, s.first) { out.append((" ", isC)) }
                out.append((s, isC))
                last = s.last
            }
        }
        return out
    }

    func stitchedText() -> String { pieces().map(\.0).joined() }

    private func emit() { onDisplay?(pieces()) }
}

// MARK: - 逐字渲染模型

/// 每个字有自己的「出生时间」与「锁定时间」：
/// - 未变化的字（LCS 匹配）保留原时间 → 纹丝不动
/// - 新出现/被纠正的字原地柔和浮现（0.22s），新追加的一串按 18ms 递进，像自然书写
/// - 待定 → 锁定：透明度 0.58 → 0.95 平滑过渡（0.4s）
/// - 被纠掉的字直接移除（不做回删动画），排版只在追加处变化
final class CaptionModel {
    struct Cell {
        var ch: Character
        var born: Double
        var committed: Bool
        var committedAt: Double
    }
    private(set) var cells: [Cell] = []
    private(set) var version = 0

    var isEmpty: Bool { cells.isEmpty }
    var plain: String { String(cells.map(\.ch)) }

    func clear() { cells = []; version += 1 }

    func update(_ pieces: [(String, Bool)], now: Double) {
        var newChars: [(Character, Bool)] = []
        for (s, c) in pieces { for ch in s { newChars.append((ch, c)) } }

        let old = cells
        // 公共前缀
        var p = 0
        while p < old.count && p < newChars.count && old[p].ch == newChars[p].0 { p += 1 }
        // 剩余部分 LCS
        let a = Array(old[p...]), b = Array(newChars[p...])
        var match = [Int?](repeating: nil, count: b.count)
        if !a.isEmpty && !b.isEmpty && a.count * b.count <= 40_000 {
            var dp = [[Int]](repeating: [Int](repeating: 0, count: b.count + 1), count: a.count + 1)
            for i in stride(from: a.count - 1, through: 0, by: -1) {
                for j in stride(from: b.count - 1, through: 0, by: -1) {
                    dp[i][j] = a[i].ch == b[j].0 ? dp[i + 1][j + 1] + 1 : max(dp[i + 1][j], dp[i][j + 1])
                }
            }
            var i = 0, j = 0
            while i < a.count && j < b.count {
                if a[i].ch == b[j].0 { match[j] = i; i += 1; j += 1 }
                else if dp[i + 1][j] >= dp[i][j + 1] { i += 1 } else { j += 1 }
            }
        }

        var result: [Cell] = Array(old[..<p])
        for k in 0..<p where newChars[k].1 && !result[k].committed {
            result[k].committed = true
            result[k].committedAt = now
        }
        var fresh = 0
        for (j, (ch, isC)) in b.enumerated() {
            if let i = match[j] {
                var cell = a[i]
                if isC && !cell.committed { cell.committed = true; cell.committedAt = now }
                if !isC { cell.committed = false }
                result.append(cell)
            } else {
                let born = now + min(0.30, Double(fresh) * 0.018)
                fresh += 1
                result.append(Cell(ch: ch, born: born, committed: isC, committedAt: isC ? born - 1 : 0))
            }
        }
        // 待定区的标点不得早于它前面的字浮现（避免「。」悬在一段空白后面）
        if result.count > 1 {
            for i in 1..<result.count where !result[i].committed && NormText.isPunct(result[i].ch)
                && result[i].born < result[i - 1].born {
                result[i].born = result[i - 1].born + 0.018
            }
        }
        if result.map(\.ch) != old.map(\.ch) { version += 1 }
        cells = result
    }

    private static func ease(_ x: Double) -> Double {
        let t = min(1, max(0, x))
        return t * t * (3 - 2 * t)
    }

    func attributed(at t: Double, dim: Double = 1.0) -> AttributedString {
        var out = AttributedString()
        var runChars = ""
        var runAlpha = -1.0
        func flush() {
            guard !runChars.isEmpty else { return }
            var s = AttributedString(runChars)
            s.foregroundColor = HUDStyle.ink.opacity(runAlpha)
            out.append(s)
            runChars = ""
        }
        for c in cells {
            let appear = Self.ease((t - c.born) / 0.22)
            var base = HUDStyle.tentativeAlpha
            if c.committed {
                let k = c.committedAt < c.born ? 1.0 : Self.ease((t - c.committedAt) / 0.4)
                base = HUDStyle.tentativeAlpha + (HUDStyle.committedAlpha - HUDStyle.tentativeAlpha) * k
            }
            let alpha = (base * appear * dim * 50).rounded() / 50
            if alpha != runAlpha { flush(); runAlpha = alpha }
            runChars.append(c.ch)
        }
        flush()
        return out
    }
}

// MARK: - 光标定位（辅助功能 API）

enum CaretLocator {
    /// 返回 Cocoa 屏幕坐标下的文本光标矩形；不可用时返回 nil（→ 字幕回落到胶囊上方）
    static func caretRect() -> NSRect? {
        guard AXIsProcessTrusted() else { return nil }
        let sys = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(sys, 0.12)
        var focusedRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(sys, kAXFocusedUIElementAttribute as CFString, &focusedRef) == .success,
              let focusedRef, CFGetTypeID(focusedRef) == AXUIElementGetTypeID() else { return nil }
        let elem = focusedRef as! AXUIElement
        AXUIElementSetMessagingTimeout(elem, 0.12)

        var rangeRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(elem, kAXSelectedTextRangeAttribute as CFString, &rangeRef) == .success,
              let rangeRef, CFGetTypeID(rangeRef) == AXValueGetTypeID() else { return nil }
        var sel = CFRange()
        guard AXValueGetValue(rangeRef as! AXValue, .cfRange, &sel) else { return nil }

        func bounds(_ r: CFRange) -> CGRect? {
            var r = r
            guard let v = AXValueCreate(.cfRange, &r) else { return nil }
            var out: CFTypeRef?
            guard AXUIElementCopyParameterizedAttributeValue(elem, kAXBoundsForRangeParameterizedAttribute as CFString, v, &out) == .success,
                  let out, CFGetTypeID(out) == AXValueGetTypeID() else { return nil }
            var rect = CGRect.zero
            guard AXValueGetValue(out as! AXValue, .cgRect, &rect) else { return nil }
            return rect
        }

        var rect = bounds(CFRange(location: sel.location + sel.length, length: 0))
        if rect == nil || rect!.height < 4 || rect!.origin == .zero, sel.location > 0,
           let prev = bounds(CFRange(location: sel.location + sel.length - 1, length: 1)), prev.height >= 4 {
            rect = CGRect(x: prev.maxX, y: prev.minY, width: 1, height: prev.height)
        }
        guard var r = rect, r.height >= 4, r.height < 120, r.origin != .zero else { return nil }
        let primaryH = NSScreen.screens.first?.frame.height ?? 0
        r.origin.y = primaryH - r.origin.y - r.height
        r.size.width = max(1, r.width)
        guard NSScreen.screens.contains(where: { $0.frame.insetBy(dx: -2, dy: -2).intersects(r) }) else { return nil }
        return r
    }
}

// MARK: - 状态

enum CaptionAnchor: Equatable {
    case capsule                  // 无光标：胶囊上方
    case caretBelow, caretAbove   // 有光标：光标下方 / 上方
}

final class HUDState: ObservableObject {
    @Published var phase: HUDPhase = .recording
    @Published var visible = false
    @Published var position: HUDPosition = .bottomFloating
    @Published var anchor: CaptionAnchor = .capsule
    @Published var captionVisible = false
    @Published var captionVersion = 0
    @Published var captionDim = false
    @Published var doneLabel = ""
    @Published var doneIsWarning = false
    let caption = CaptionModel()
    var audioLevel: Double = 0
}

// MARK: - 材质

final class GlassBackdropNSView: NSVisualEffectView {
    var fixedRadius: CGFloat?
    override func setFrameSize(_ newSize: NSSize) { super.setFrameSize(newSize); updateCorner() }
    override func layout() { super.layout(); updateCorner() }
    func updateCorner() {
        wantsLayer = true
        layer?.cornerCurve = fixedRadius == nil ? .circular : .continuous
        layer?.cornerRadius = fixedRadius ?? min(bounds.width, bounds.height) / 2
        layer?.masksToBounds = true
    }
}

struct GlassBackdrop: NSViewRepresentable {
    var fixedRadius: CGFloat?
    func makeNSView(context: Context) -> GlassBackdropNSView {
        let v = GlassBackdropNSView()
        v.material = .hudWindow
        v.blendingMode = .behindWindow
        v.state = .active
        v.appearance = NSAppearance(named: .darkAqua)
        v.fixedRadius = fixedRadius
        return v
    }
    func updateNSView(_ v: GlassBackdropNSView, context: Context) { v.fixedRadius = fixedRadius; v.updateCorner() }
}

enum GrainTexture {
    static let image: NSImage = {
        let w = 128, h = 128
        var bytes = [UInt8](repeating: 0, count: w * h * 4)
        var seed: UInt64 = 0x9E37_79B9_7F4A_7C15
        for i in 0..<(w * h) {
            seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            let v = UInt8(truncatingIfNeeded: seed >> 56)
            bytes[i * 4] = v; bytes[i * 4 + 1] = v; bytes[i * 4 + 2] = v; bytes[i * 4 + 3] = 255
        }
        let provider = CGDataProvider(data: Data(bytes) as CFData)!
        let cg = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                         space: CGColorSpaceCreateDeviceRGB(),
                         bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                         provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
        return NSImage(cgImage: cg, size: NSSize(width: w / 2, height: h / 2))
    }()
}

struct OuterShadow<S: Shape>: View {
    let shape: S
    var strength: Double = 1
    var body: some View {
        ZStack {
            shape.fill(Color.black)
                .shadow(color: .black.opacity(0.40 * strength), radius: 16, x: 0, y: 8)
                .shadow(color: .black.opacity(0.30 * strength), radius: 2.5, x: 0, y: 1)
            shape.fill(Color.black).blendMode(.destinationOut)
        }
        .compositingGroup()
        .allowsHitTesting(false)
    }
}

struct ObsidianGlass<S: InsettableShape>: View {
    let shape: S
    var fixedRadius: CGFloat? = nil
    var rim: Double = 1.0
    var tint: Double = 0.74

    var body: some View {
        let r = min(1.5, max(0.0, rim))
        ZStack {
            GlassBackdrop(fixedRadius: fixedRadius)
            HUDStyle.obsidian.opacity(tint)
            Image(nsImage: GrainTexture.image).resizable(resizingMode: .tile).opacity(0.022)
            LinearGradient(stops: [.init(color: .white.opacity(0.06), location: 0.0),
                                   .init(color: .white.opacity(0.0), location: 0.55)],
                           startPoint: .top, endPoint: .bottom)
        }
        .clipShape(shape)
        .overlay(
            shape.strokeBorder(
                LinearGradient(stops: [
                    .init(color: HUDStyle.ink.opacity(0.26 * r), location: 0.0),
                    .init(color: HUDStyle.ink.opacity(0.07 * r), location: 0.42),
                    .init(color: HUDStyle.ink.opacity(0.04 * r), location: 0.70),
                    .init(color: HUDStyle.ink.opacity(0.12 * r), location: 1.0),
                ], startPoint: .top, endPoint: .bottom),
                lineWidth: 0.6)
        )
        .background(shape.stroke(Color.black.opacity(0.55), lineWidth: 1.0))
        .background(OuterShadow(shape: shape))
    }
}

// MARK: - 动效部件

struct BlurFade: ViewModifier {
    let active: Bool
    func body(content: Content) -> some View {
        content.blur(radius: active ? 3 : 0).opacity(active ? 0 : 1).scaleEffect(active ? 0.8 : 1)
    }
}

struct CaptionInOut: ViewModifier {
    let active: Bool
    let dy: CGFloat
    func body(content: Content) -> some View {
        content.opacity(active ? 0 : 1).offset(y: active ? dy : 0).blur(radius: active ? 3 : 0)
    }
}

extension AnyTransition {
    static var blurFade: AnyTransition {
        .modifier(active: BlurFade(active: true), identity: BlurFade(active: false))
    }
    static var morphSwap: AnyTransition {
        .asymmetric(insertion: blurFade.animation(HUDStyle.morph.delay(0.14)),
                    removal: blurFade.animation(.easeOut(duration: 0.12)))
    }
    static func caption(dy: CGFloat) -> AnyTransition {
        .modifier(active: CaptionInOut(active: true, dy: dy), identity: CaptionInOut(active: false, dy: 0))
    }
}

struct BreathingDot: View {
    let t: Double
    let level: Double
    var body: some View {
        let breath = 0.5 + 0.5 * sin(t * 2.1)
        Circle()
            .fill(HUDStyle.ink.opacity(0.80 + 0.18 * breath))
            .frame(width: 5, height: 5)
            .shadow(color: HUDStyle.ink.opacity(0.35 + 0.25 * breath + 0.3 * level), radius: 2 + 1.6 * breath + 2.6 * level)
            .frame(width: 6, height: 6)
    }
}

struct GlassSheen: View {
    let t: Double
    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let p = (t.truncatingRemainder(dividingBy: 1.7)) / 1.7
            LinearGradient(stops: [.init(color: .white.opacity(0.0), location: 0.0),
                                   .init(color: .white.opacity(0.06), location: 0.5),
                                   .init(color: .white.opacity(0.0), location: 1.0)],
                           startPoint: .leading, endPoint: .trailing)
                .frame(width: w * 0.6)
                .offset(x: -w * 0.65 + p * w * 1.7)
        }
        .allowsHitTesting(false)
    }
}

struct RimComet<S: InsettableShape>: View {
    let t: Double
    let shape: S
    var body: some View {
        shape.strokeBorder(
            AngularGradient(stops: [
                .init(color: HUDStyle.ink.opacity(0.0), location: 0.0),
                .init(color: HUDStyle.ink.opacity(0.0), location: 0.34),
                .init(color: HUDStyle.ink.opacity(0.65), location: 0.5),
                .init(color: HUDStyle.ink.opacity(0.0), location: 0.66),
                .init(color: HUDStyle.ink.opacity(0.0), location: 1.0),
            ], center: .center, angle: .degrees((t * 170).truncatingRemainder(dividingBy: 360))),
            lineWidth: 0.8)
        .allowsHitTesting(false)
    }
}

struct CheckmarkShape: Shape {
    func path(in r: CGRect) -> Path {
        var p = Path()
        p.move(to: CGPoint(x: r.minX + r.width * 0.12, y: r.minY + r.height * 0.54))
        p.addLine(to: CGPoint(x: r.minX + r.width * 0.40, y: r.minY + r.height * 0.80))
        p.addLine(to: CGPoint(x: r.minX + r.width * 0.90, y: r.minY + r.height * 0.22))
        return p
    }
}

struct CheckmarkView: View {
    @State private var progress: CGFloat = 0
    var body: some View {
        CheckmarkShape()
            .trim(from: 0, to: progress)
            .stroke(HUDStyle.confirm, style: StrokeStyle(lineWidth: 1.9, lineCap: .round, lineJoin: .round))
            .frame(width: 12, height: 12)
            .shadow(color: HUDStyle.confirm.opacity(0.55), radius: 4)
            .onAppear {
                withAnimation(.timingCurve(0.3, 0.0, 0.1, 1.0, duration: 0.42).delay(0.12)) { progress = 1 }
            }
    }
}

// MARK: - 声波

final class WaveEngine {
    private var lastT: Double = 0
    private(set) var displayLevel: Double = 0
    private var slots = [Double](repeating: 0, count: 64)

    private static func hash(_ i: Int, _ salt: Int) -> Double {
        var x = UInt64(bitPattern: Int64(i &* 73_856_093 ^ salt &* 19_349_663))
        x ^= x >> 33; x = x &* 0xff51_afd7_ed55_8ccd; x ^= x >> 33
        return Double(x % 10_000) / 10_000
    }

    func draw(_ ctx: inout GraphicsContext, size: CGSize, t: Double, input: Double, phase: HUDPhase) {
        let dt = lastT == 0 ? 1.0 / 60.0 : min(0.05, max(0.0, t - lastT))
        lastT = t
        let target = phase == .recording ? input : 0
        let lk = target > displayLevel ? 1 - exp(-dt / 0.045) : 1 - exp(-dt / 0.22)
        displayLevel += (target - displayLevel) * lk

        let barW: CGFloat = 2.0, gap: CGFloat = 2.4, pitch = barW + gap
        let count = max(1, Int((size.width + gap) / pitch))
        let x0 = (size.width - (CGFloat(count) * pitch - gap)) / 2
        let minH: CGFloat = 2.4, maxH = size.height
        let mid = Double(count - 1) / 2
        ctx.addFilter(.shadow(color: HUDStyle.ink.opacity(0.28), radius: 2.2))

        for i in 0..<count {
            let k = Double(i) - mid
            let slot = min(slots.count - 1, max(0, Int((k + 32).rounded())))
            let x = mid > 0 ? k / mid : 0
            let env = exp(-x * x * 1.6)
            let barTarget: Double
            switch phase {
            case .recording:
                let fast = 0.5 + 0.5 * sin(t * (6.5 + Self.hash(slot, 1) * 4.5) + Self.hash(slot, 2) * 6.283)
                let slow = 0.5 + 0.5 * sin(t * (2.6 + Self.hash(slot, 3) * 2.0) + Self.hash(slot, 4) * 6.283)
                let flutter = 0.50 + 0.50 * (0.6 * fast + 0.4 * slow)
                let idle = 0.05 + 0.04 * (0.5 + 0.5 * sin(t * 1.7 - x * 2.4))
                barTarget = idle + (1 - idle) * displayLevel * (0.2 + 0.8 * env) * flutter
            case .transcribing, .done:
                let w = 0.5 + 0.5 * sin(t * 5.6 - x * 3.0)
                barTarget = 0.16 + 0.40 * w * w
            }
            let s = slots[slot]
            let sk = barTarget > s ? 1 - exp(-dt / 0.05) : 1 - exp(-dt / 0.15)
            let a = s + (barTarget - s) * sk
            slots[slot] = a
            let h = minH + (maxH - minH) * CGFloat(min(1, a))
            let rect = CGRect(x: x0 + CGFloat(i) * pitch, y: (size.height - h) / 2, width: barW, height: h)
            let edgeFade = min(1.0, (1 - abs(x)) * 3.0 + 0.35)
            let alpha = (0.42 + 0.55 * min(1.0, a * 1.6)) * edgeFade
            ctx.fill(Path(roundedRect: rect, cornerRadius: barW / 2), with: .color(HUDStyle.ink.opacity(alpha)))
        }
    }
}

// MARK: - 胶囊

struct CapsuleHUD: View {
    @ObservedObject var state: HUDState
    let t: Double
    let engine: WaveEngine

    var body: some View {
        let phase = state.phase
        let shape = Capsule(style: .circular)
        let (w, h) = HUDStyle.capsuleSize(phase, visible: state.visible, warning: state.doneIsWarning)
        let breath = 0.5 + 0.5 * sin(t * 1.9)
        let rim: Double = phase == .recording ? 0.80 + 0.18 * breath + 0.45 * engine.displayLevel
            : (phase == .transcribing ? 0.70 : 1.10)

        content
            .padding(.horizontal, w == nil ? 13 : 0)
            .frame(width: w, height: h)
            .clipShape(shape)
            .background(ObsidianGlass(shape: shape, rim: rim))
            .overlay {
                if phase == .transcribing {
                    ZStack {
                        GlassSheen(t: t).clipShape(shape)
                        RimComet(t: t, shape: shape)
                    }
                    .transition(.opacity)
                }
            }
            .opacity(state.visible ? 1 : 0)
    }

    @ViewBuilder
    private var content: some View {
        let phase = state.phase
        HStack(spacing: 0) {
            if phase == .recording {
                BreathingDot(t: t, level: engine.displayLevel)
                    .padding(.trailing, 7)
                    .transition(.morphSwap)
            }
            if phase != .done {
                Canvas { ctx, size in
                    engine.draw(&ctx, size: size, t: t, input: state.audioLevel, phase: phase)
                }
                .frame(width: phase == .recording ? 34 : 22, height: phase == .recording ? 16 : 12)
                .transition(.morphSwap)
            }
            if phase == .done {
                if state.doneIsWarning {
                    HStack(spacing: 6) {
                        Circle().fill(HUDStyle.warn).frame(width: 5, height: 5)
                        Text(state.doneLabel)
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(HUDStyle.ink.opacity(0.92))
                            .fixedSize()
                    }
                    .transition(.morphSwap)
                } else {
                    CheckmarkView().transition(.morphSwap)
                }
            }
        }
    }
}

// MARK: - 字幕气泡

final class OverflowBox { var overflow = false }

/// 宽度贴合文字（≤ maxWidth），高度最多 3 行；超出时底部对齐、旧行向上滚出。
/// subviews[1] 是隐形「标尺」：同字体同行距的 3 行文字，实测高度 = 裁切高度，保证裁切线落在行间。
struct CaptionLayout: Layout {
    var maxWidth: CGFloat
    let box: OverflowBox

    private func maxHeight(_ subviews: Subviews) -> CGFloat {
        subviews.count > 1 ? subviews[1].sizeThatFits(.unspecified).height : HUDStyle.captionMaxTextHeight
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        guard let s = subviews.first else { return .zero }
        let ideal = s.sizeThatFits(.unspecified)
        let w = ceil(min(ideal.width, maxWidth))
        let full = s.sizeThatFits(ProposedViewSize(width: w, height: nil)).height
        let maxH = maxHeight(subviews)
        box.overflow = full > maxH + 1
        return CGSize(width: w, height: min(full, maxH))
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        guard let s = subviews.first else { return }
        let full = s.sizeThatFits(ProposedViewSize(width: bounds.width, height: nil)).height
        s.place(at: CGPoint(x: bounds.minX, y: bounds.maxY - full), anchor: .topLeading,
                proposal: ProposedViewSize(width: bounds.width, height: full))
        if subviews.count > 1 {
            subviews[1].place(at: CGPoint(x: bounds.minX, y: bounds.minY - 2000), anchor: .topLeading, proposal: .unspecified)
        }
    }
}

struct CaptionBubble: View {
    let model: CaptionModel
    let version: Int
    let t: Double
    let dim: Bool
    let maxWidth: CGFloat
    @State private var box = OverflowBox()

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: 14, style: .continuous)
        let fade = box.overflow
        CaptionLayout(maxWidth: maxWidth, box: box) {
            Text(model.attributed(at: t, dim: dim ? 0.72 : 1.0))
                .font(.system(size: HUDStyle.captionFontSize, weight: .regular))
                .lineSpacing(HUDStyle.captionLineSpacing)
                .multilineTextAlignment(.leading)
                .contentTransition(.identity)
                .fixedSize(horizontal: false, vertical: true)
            Text(Array(repeating: "国Ag", count: HUDStyle.captionMaxLines).joined(separator: "\n"))
                .font(.system(size: HUDStyle.captionFontSize, weight: .regular))
                .lineSpacing(HUDStyle.captionLineSpacing)
                .fixedSize()
                .hidden()
        }
        .clipped()
        .mask(
            LinearGradient(stops: [.init(color: .black.opacity(fade ? 0 : 1), location: 0),
                                   .init(color: .black, location: fade ? 0.22 : 0)],
                           startPoint: .top, endPoint: .bottom)
        )
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(ObsidianGlass(shape: shape, fixedRadius: 14, rim: 0.8, tint: 0.80))
        .id(0)
    }
}

// MARK: - 根视图

/// 胶囊面板：胶囊 +（无光标时）上方字幕
struct HUDRootView: View {
    @ObservedObject var state: HUDState
    @State private var engine = WaveEngine()

    var body: some View {
        let top = state.position == .topIsland
        let showCaption = state.captionVisible && state.anchor == .capsule && !state.caption.isEmpty
        TimelineView(.animation) { tl in
            let t = tl.date.timeIntervalSinceReferenceDate
            VStack(spacing: 10) {
                if top { CapsuleHUD(state: state, t: t, engine: engine) }
                if showCaption {
                    CaptionBubble(model: state.caption, version: state.captionVersion, t: t,
                                  dim: state.captionDim, maxWidth: 400)
                        .transition(.caption(dy: top ? -8 : 8))
                }
                if !top { CapsuleHUD(state: state, t: t, engine: engine) }
            }
            .offset(y: state.visible ? 0 : (top ? -6 : 6))
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: top ? .top : .bottom)
            .padding(top ? .top : .bottom, top ? 10 : 26)
        }
    }
}

/// 光标字幕面板：左对齐到光标 x，位于光标下方（或上方）
struct CaretCaptionRootView: View {
    @ObservedObject var state: HUDState
    static let inset: CGFloat = 16

    var body: some View {
        let below = state.anchor == .caretBelow
        let show = state.captionVisible && state.anchor != .capsule && !state.caption.isEmpty
        TimelineView(.animation(paused: !show)) { tl in
            let t = tl.date.timeIntervalSinceReferenceDate
            ZStack(alignment: below ? .topLeading : .bottomLeading) {
                Color.clear
                if show {
                    CaptionBubble(model: state.caption, version: state.captionVersion, t: t,
                                  dim: state.captionDim, maxWidth: 380)
                        .transition(.caption(dy: below ? -6 : 6))
                }
            }
            .padding(Self.inset)
        }
    }
}

// MARK: - 控制器（两个 NSPanel：胶囊 / 光标字幕）

final class HUDController {
    let state = HUDState()
    private let panel: NSPanel
    private let caretPanel: NSPanel
    private var hideWork: DispatchWorkItem?
    static let hostSize = CGSize(width: 520, height: 220)
    static let caretHostSize = CGSize(width: 460, height: 150)
    var preferMainScreen = false

    private static func makePanel(size: CGSize) -> NSPanel {
        let p = NSPanel(contentRect: NSRect(origin: .zero, size: size),
                        styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        p.level = .statusBar
        p.isOpaque = false
        p.backgroundColor = .clear
        p.hasShadow = false
        p.ignoresMouseEvents = true
        p.hidesOnDeactivate = false
        p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle, .stationary]
        return p
    }

    private static func host<V: View>(_ v: V, size: CGSize) -> NSHostingView<V> {
        let h = NSHostingView(rootView: v)
        h.sizingOptions = []
        h.frame = NSRect(origin: .zero, size: size)
        h.wantsLayer = true
        h.layer?.backgroundColor = NSColor.clear.cgColor
        return h
    }

    init(position: HUDPosition = .bottomFloating) {
        state.position = position
        panel = Self.makePanel(size: Self.hostSize)
        panel.contentView = Self.host(HUDRootView(state: state), size: Self.hostSize)
        caretPanel = Self.makePanel(size: Self.caretHostSize)
        caretPanel.contentView = Self.host(CaretCaptionRootView(state: state), size: Self.caretHostSize)
    }

    var windowsForSnapshot: [NSWindow] { [caretPanel, panel].filter(\.isVisible) }

    private func activeScreen() -> NSScreen? {
        if preferMainScreen { return NSScreen.screens.first }
        let mouse = NSEvent.mouseLocation
        return NSScreen.screens.first(where: { NSMouseInRect(mouse, $0.frame, false) }) ?? NSScreen.main
    }

    private func positionCapsule() {
        guard let vf = activeScreen()?.visibleFrame else { return }
        let x = vf.midX - Self.hostSize.width / 2
        let y: CGFloat = state.position == .bottomFloating ? vf.minY + 28 : vf.maxY - Self.hostSize.height
        panel.setFrameOrigin(NSPoint(x: round(x), y: round(y)))
    }

    /// 根据光标位置决定字幕锚点；nil → 胶囊上方
    func anchorCaption(to caret: NSRect?) {
        guard let caret,
              let screen = NSScreen.screens.first(where: { $0.frame.intersects(caret) }) else {
            if state.anchor != .capsule { state.anchor = .capsule }
            caretPanel.orderOut(nil)
            return
        }
        let vf = screen.visibleFrame
        let inset = CaretCaptionRootView.inset
        let gap: CGFloat = 6
        let bubbleMaxH = HUDStyle.captionMaxTextHeight + 20
        let below = caret.minY - gap - bubbleMaxH >= vf.minY + 4
        let textInset: CGFloat = 14
        var x = caret.minX - inset - textInset
        x = min(max(x, vf.minX + 4 - inset), vf.maxX - Self.caretHostSize.width + inset - 4)
        let y = below ? caret.minY - gap + inset - Self.caretHostSize.height : caret.maxY + gap - inset
        caretPanel.setFrameOrigin(NSPoint(x: round(x), y: round(y)))
        let a: CaptionAnchor = below ? .caretBelow : .caretAbove
        if state.anchor != a { state.anchor = a }
        caretPanel.orderFrontRegardless()
    }

    func showRecording(caret: NSRect?) {
        hideWork?.cancel()
        var tx = Transaction()
        tx.disablesAnimations = true
        withTransaction(tx) {
            state.phase = .recording
            state.caption.clear()
            state.captionVersion = state.caption.version
            state.captionVisible = false
            state.captionDim = false
            state.doneIsWarning = false
        }
        state.audioLevel = 0
        positionCapsule()
        anchorCaption(to: caret)
        panel.orderFrontRegardless()
        DispatchQueue.main.async { withAnimation(HUDStyle.appear) { self.state.visible = true } }
    }

    func updateLevel(dBFS: Double) { state.audioLevel = HUDLevelMapper.normalized(dBFS: dBFS) }

    /// 流式字幕：pieces = [(文本, 是否已锁定)]
    func updateCaption(_ pieces: [(String, Bool)]) {
        let model = state.caption
        model.update(pieces, now: Date().timeIntervalSinceReferenceDate)
        guard model.version != state.captionVersion || state.captionVisible == model.isEmpty else { return }
        withAnimation(HUDStyle.captionLayout) {
            state.captionVersion = model.version
            state.captionVisible = !model.isEmpty
        }
    }

    func showTranscribing() {
        state.audioLevel = 0
        withAnimation(HUDStyle.morph) {
            state.phase = .transcribing
            state.captionDim = true
        }
    }

    /// 终稿：与当前显示做逐字 diff，只有不同的字原地浮现
    func showFinal(_ text: String) {
        withAnimation(.easeOut(duration: 0.3)) { state.captionDim = false }
        updateCaption([(text, true)])
    }

    func showDone(autoHideAfter delay: TimeInterval = 0.9, completion: (() -> Void)? = nil) {
        hideWork?.cancel()
        withAnimation(HUDStyle.morph) {
            state.doneIsWarning = false
            state.phase = .done
            state.captionVisible = false
        }
        let work = DispatchWorkItem { [weak self] in self?.hide(completion: completion) }
        hideWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: work)
    }

    /// 提示 / 错误：默认只在底胶囊显示「琥珀点 + 文案」；传入 detail 时才在上方显示详细说明气泡
    func showNotice(_ pillLabel: String, detail: String? = nil, isWarning: Bool = true, autoHideAfter delay: TimeInterval = 2.2) {
        hideWork?.cancel()
        let wasVisible = panel.isVisible && state.visible
        if !wasVisible { positionCapsule() }
        caretPanel.orderOut(nil)
        let detailText = detail?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let hasDetail = !detailText.isEmpty
        var tx = Transaction()
        tx.disablesAnimations = true
        withTransaction(tx) {
            state.anchor = .capsule
            state.caption.clear()
        }
        if hasDetail {
            state.caption.update([(detailText, true)], now: Date().timeIntervalSinceReferenceDate)
        }
        let apply = {
            self.state.phase = .done
            self.state.doneLabel = pillLabel
            self.state.doneIsWarning = isWarning
            self.state.captionDim = false
            self.state.captionVersion = self.state.caption.version
            self.state.captionVisible = hasDetail
        }
        if wasVisible {
            withAnimation(HUDStyle.morph, apply)
        } else {
            withTransaction(tx, apply)
            panel.orderFrontRegardless()
            DispatchQueue.main.async { withAnimation(HUDStyle.appear) { self.state.visible = true } }
        }
        let work = DispatchWorkItem { [weak self] in self?.hide() }
        hideWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: work)
    }

    func hide(completion: (() -> Void)? = nil) {
        hideWork?.cancel()
        withAnimation(HUDStyle.disappear, completionCriteria: .logicallyComplete) {
            state.visible = false
            state.captionVisible = false
        } completion: { [weak self] in
            guard let self else { completion?(); return }
            if !self.state.visible {
                self.panel.orderOut(nil)
                self.caretPanel.orderOut(nil)
            }
            completion?()
        }
    }
}

// MARK: - WAV 封装

/// 增量读取 AVAudioRecorder 正在写入的 16k/16bit/mono WAV：每次只读新增字节，不再整文件重读
final class LiveWavReader {
    private let handle: FileHandle
    private var readPos: UInt64?
    private var carry: UInt8?

    init?(url: URL) {
        guard let h = try? FileHandle(forReadingFrom: url) else { return nil }
        handle = h
    }

    deinit { try? handle.close() }

    func readNew() -> [Int16] {
        if readPos == nil {
            try? handle.seek(toOffset: 0)
            guard let head = try? handle.read(upToCount: 8192), head.count > 12 else { return [] }
            let bytes = [UInt8](head)
            var off = 12
            while off + 8 <= bytes.count {
                let id = String(decoding: bytes[off..<(off + 4)], as: UTF8.self)
                let size = Int(bytes[off + 4]) | Int(bytes[off + 5]) << 8 | Int(bytes[off + 6]) << 16 | Int(bytes[off + 7]) << 24
                if id == "data" { readPos = UInt64(off + 8); break }
                off += 8 + size + (size % 2)
            }
            if readPos == nil { return [] }
        }
        guard let pos = readPos else { return [] }
        try? handle.seek(toOffset: pos)
        guard let chunk = try? handle.readToEnd(), !chunk.isEmpty else { return [] }
        readPos = pos + UInt64(chunk.count)
        var bytes = [UInt8](chunk)
        if let c = carry { bytes.insert(c, at: 0); carry = nil }
        if bytes.count % 2 == 1 { carry = bytes.removeLast() }
        return bytes.withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) }
    }
}

enum WavIO {
    static func wav(_ pcm: ArraySlice<Int16>, sr: Int = 16000) -> Data {
        var d = Data()
        func u32(_ v: UInt32) { var x = v.littleEndian; d.append(Data(bytes: &x, count: 4)) }
        func u16(_ v: UInt16) { var x = v.littleEndian; d.append(Data(bytes: &x, count: 2)) }
        let bytes = UInt32(pcm.count * 2)
        d.append(contentsOf: Array("RIFF".utf8)); u32(36 + bytes); d.append(contentsOf: Array("WAVE".utf8))
        d.append(contentsOf: Array("fmt ".utf8)); u32(16); u16(1); u16(1); u32(UInt32(sr)); u32(UInt32(sr * 2)); u16(2); u16(16)
        d.append(contentsOf: Array("data".utf8)); u32(bytes)
        pcm.withUnsafeBufferPointer { d.append(Data(buffer: $0)) }
        return d
    }

    static func readPCM16(_ url: URL) -> [Int16]? {
        guard let raw = try? Data(contentsOf: url), raw.count > 44 else { return nil }
        var off = 12
        while off + 8 <= raw.count {
            let id = String(decoding: raw[off..<(off + 4)], as: UTF8.self)
            let size = Int(raw[(off + 4)..<(off + 8)].withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) })
            if id == "data" {
                let end = min(raw.count, off + 8 + size)
                return raw[(off + 8)..<end].withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) }
            }
            off += 8 + size + (size % 2)
        }
        return nil
    }
}

// MARK: - 内置独立暗黑设置窗口

final class SettingsWindowController: NSObject, NSWindowDelegate, WKScriptMessageHandler {
    private var window: NSWindow?
    private var webView: WKWebView?
    weak var appDelegate: AppDelegate?

    func show() {
        if window == nil {
            buildWindow()
        }
        guard let window = window else { return }
        if webView?.url == nil {
            webView?.load(URLRequest(url: uiURL, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 10))
        } else {
            webView?.reload()
        }
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        pushPermissionsToWeb()
    }

    private func buildWindow() {
        let config = WKWebViewConfiguration()
        let bridgeJS = """
        window.voiceDictateBridge = {
            permissions: { mic: false, accessibility: false, inputMonitoring: false },
            openSettings: function(pane) {
                window.webkit.messageHandlers.voiceDictate.postMessage({ action: "openSettings", pane: pane });
            },
            startDrag: function() {
                window.webkit.messageHandlers.voiceDictate.postMessage({ action: "startDrag" });
            },
            configUpdated: function() {
                window.webkit.messageHandlers.voiceDictate.postMessage({ action: "configUpdated" });
            }
        };
        """
        config.userContentController.addUserScript(
            WKUserScript(source: bridgeJS, injectionTime: .atDocumentStart, forMainFrameOnly: true)
        )
        config.userContentController.add(self, name: "voiceDictate")

        let rect = NSRect(x: 0, y: 0, width: 780, height: 580)
        let win = NSWindow(
            contentRect: rect,
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        win.minSize = NSSize(width: 680, height: 480)
        win.title = "Voice Dictate 设置"
        win.titleVisibility = .hidden
        win.titlebarAppearsTransparent = true
        win.isMovableByWindowBackground = true
        win.appearance = NSAppearance(named: .darkAqua)
        win.backgroundColor = NSColor(srgbRed: 0.086, green: 0.090, blue: 0.106, alpha: 1.0)
        win.delegate = self

        let wv = WKWebView(frame: rect, configuration: config)
        wv.setValue(false, forKey: "drawsBackground")
        win.contentView = wv
        win.center()

        self.window = win
        self.webView = wv
    }

    func pushPermissionsToWeb() {
        let mic = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
        let ax = AXIsProcessTrusted()
        let listen = CGPreflightListenEventAccess()
        let js = """
        if (window.voiceDictateBridge) {
            window.voiceDictateBridge.permissions = {
                mic: \(mic ? "true" : "false"),
                accessibility: \(ax ? "true" : "false"),
                inputMonitoring: \(listen ? "true" : "false")
            };
        }
        """
        webView?.evaluateJavaScript(js, completionHandler: nil)
    }

    func windowDidBecomeKey(_ notification: Notification) {
        pushPermissionsToWeb()
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        sender.orderOut(nil)
        return false
    }

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let body = message.body as? [String: Any],
              let action = body["action"] as? String else { return }

        switch action {
        case "startDrag":
            if let win = window, let evt = NSApp.currentEvent {
                win.performDrag(with: evt)
            }
        case "configUpdated":
            appDelegate?.refreshConfig()
        case "openSettings":
            guard let pane = body["pane"] as? String else { return }
            switch pane {
            case "mic":
                appDelegate?.openMicSettings()
            case "accessibility":
                appDelegate?.openAccessibilitySettings()
            case "input":
                appDelegate?.openInputMonitoringSettings()
            default:
                break
            }
        default:
            break
        }
    }
}

// MARK: - 自定义快捷键解析与匹配

enum HotkeySpec {
    case none
    case fn
    case modifierOnly(keyCode: Int64)
    case combo(keyCode: Int64, flags: CGEventFlags)

    static let keyCodeMap: [String: Int64] = [
        "SPACE": 49, "RETURN": 36, "ENTER": 36, "TAB": 48, "BACKSPACE": 51, "DELETE": 117,
        "A": 0, "S": 1, "D": 2, "F": 3, "H": 4, "G": 5, "Z": 6, "X": 7, "C": 8, "V": 9,
        "B": 11, "Q": 12, "W": 13, "E": 14, "R": 15, "Y": 16, "T": 17, "1": 18, "2": 19,
        "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28,
        "0": 29, "]": 30, "O": 31, "U": 32, "[": 33, "I": 34, "P": 35, "L": 37, "J": 38,
        "'": 39, "K": 40, ";": 41, "\\": 42, ",": 43, "/": 44, "N": 45, "M": 46, ".": 47,
        "`": 50,
        "F1": 122, "F2": 120, "F3": 99, "F4": 118, "F5": 96, "F6": 97, "F7": 98, "F8": 100,
        "F9": 101, "F10": 109, "F11": 103, "F12": 111,
        "ARROWUP": 126, "ARROWDOWN": 125, "ARROWLEFT": 123, "ARROWRIGHT": 124,
    ]

    static func parse(_ raw: String) -> HotkeySpec {
        let s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if s.isEmpty { return .none }
        switch s.lowercased() {
        case "fn": return .fn
        case "right_option": return .modifierOnly(keyCode: 61)
        case "right_command": return .modifierOnly(keyCode: 54)
        case "right_control": return .modifierOnly(keyCode: 62)
        case "right_shift": return .modifierOnly(keyCode: 60)
        default: break
        }
        let parts = s.split(separator: " ").map(String.init)
        var flags: CGEventFlags = []
        var mainKey: String?
        for p in parts {
            switch p {
            case "⌃": flags.insert(.maskControl)
            case "⌥": flags.insert(.maskAlternate)
            case "⇧": flags.insert(.maskShift)
            case "⌘": flags.insert(.maskCommand)
            default: mainKey = p.uppercased()
            }
        }
        if let mk = mainKey, let code = keyCodeMap[mk] {
            return .combo(keyCode: code, flags: flags)
        }
        return .none
    }
}

// MARK: - 主应用

final class AppDelegate: NSObject, NSApplicationDelegate {
    var statusItem: NSStatusItem!
    let hud = HUDController(position: .bottomFloating)
    let settingsController = SettingsWindowController()

    var recorder: AVAudioRecorder?
    var audioURL: URL?
    var recordingStart = Date()
    var recordingGeneration = 0
    var isRecording = false
    var isBusy = false
    var hotkeyPressed = false

    // 实时配置
    var triggerMode: String = "toggle"
    var hotkeySpec: HotkeySpec = .fn
    var streamingPreview: Bool = true
    var languageCode: String = "Chinese"

    // 流式增量字幕状态
    var streamSession: StreamingSession?
    var liveReader: LiveWavReader?
    var feedTimer: Timer?

    var tap: CFMachPort?
    var tapSource: CFRunLoopSource?
    var trustPollTimer: Timer?
    var configTimer: Timer?
    var maxTimer: Timer?
    var meterTimer: Timer?

    lazy var session: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 120
        cfg.timeoutIntervalForResource = 125
        return URLSession(configuration: cfg)
    }()

    func applicationDidFinishLaunching(_ notification: Notification) {
        settingsController.appDelegate = self

        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        statusItem.button?.title = "◉"
        statusItem.button?.toolTip = "Voice Dictate（语音输入）"

        let menu = NSMenu()
        menu.addItem(NSMenuItem(title: "Voice Dictate · 本地语音输入", action: nil, keyEquivalent: ""))
        menu.addItem(NSMenuItem(title: "开始 / 停止录音", action: #selector(toggleFromMenu), keyEquivalent: ""))
        menu.addItem(NSMenuItem(title: "偏好设置…", action: #selector(openSettingsWindow), keyEquivalent: ","))
        menu.addItem(.separator())
        menu.addItem(NSMenuItem(title: "检查权限状态", action: #selector(checkPermissions), keyEquivalent: ""))
        menu.addItem(NSMenuItem(title: "打开辅助功能设置", action: #selector(openAccessibilitySettings), keyEquivalent: ""))
        menu.addItem(NSMenuItem(title: "打开输入监控设置", action: #selector(openInputMonitoringSettings), keyEquivalent: ""))
        menu.addItem(NSMenuItem(title: "打开麦克风设置", action: #selector(openMicSettings), keyEquivalent: ""))
        menu.addItem(.separator())
        menu.addItem(NSMenuItem(title: "退出 Voice Dictate", action: #selector(quit), keyEquivalent: "q"))
        for item in menu.items where item.action != nil { item.target = self }
        statusItem.menu = menu

        requestMicAccess()
        requestInputMonitoring()
        requestAccessibilityPrompt()
        refreshConfig()
        configTimer = Timer.scheduledTimer(withTimeInterval: 5.0, repeats: true) { [weak self] _ in
            self?.refreshConfig()
        }

        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
            self.installEventTap()
            self.startTrustPolling()
        }
    }

    // MARK: - 配置同步

    func refreshConfig() {
        var req = URLRequest(url: configURL)
        req.timeoutInterval = 2
        session.dataTask(with: req) { [weak self] data, resp, _ in
            guard let self = self,
                  (resp as? HTTPURLResponse)?.statusCode == 200,
                  let data = data,
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return }

            let mode = (obj["trigger_mode"] as? String) ?? "toggle"
            let rawKey: String = {
                if mode == "hold" {
                    return (obj["hold_hotkey"] as? String) ?? ""
                }
                return (obj["toggle_hotkey"] as? String) ?? (obj["hotkey"] as? String) ?? "fn"
            }()
            let preview = (obj["streaming_preview"] as? Bool) ?? true
            let lang = (obj["language"] as? String) ?? "Chinese"

            DispatchQueue.main.async {
                self.triggerMode = mode
                self.hotkeySpec = HotkeySpec.parse(rawKey)
                self.streamingPreview = preview
                self.languageCode = lang
            }
        }.resume()
    }

    // MARK: - 权限

    func requestMicAccess() {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            break
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .audio) { granted in
                DispatchQueue.main.async {
                    if !granted { self.flash("✕", "麦克风未授权") }
                }
            }
        default:
            break
        }
    }

    func requestInputMonitoring() {
        if #available(macOS 10.15, *) {
            _ = CGRequestListenEventAccess()
        }
    }

    func requestAccessibilityPrompt() {
        let opts = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
        _ = AXIsProcessTrustedWithOptions(opts)
    }

    func startTrustPolling() {
        trustPollTimer?.invalidate()
        trustPollTimer = Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) { [weak self] _ in
            guard let self = self else { return }
            if CGPreflightListenEventAccess() && self.tap == nil {
                self.installEventTap()
            }
            self.settingsController.pushPermissionsToWeb()
        }
    }

    // MARK: - 全局快捷键监听（支持自定义单键/组合键 + 单击切换/按住说话）

    func installEventTap() {
        guard tap == nil else { return }
        let mask = CGEventMask(
            (1 << CGEventType.flagsChanged.rawValue) |
            (1 << CGEventType.keyDown.rawValue) |
            (1 << CGEventType.keyUp.rawValue)
        )
        let callback: CGEventTapCallBack = { _, type, event, refcon in
            if let refcon = refcon {
                let me = Unmanaged<AppDelegate>.fromOpaque(refcon).takeUnretainedValue()
                if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                    if let tap = me.tap { CGEvent.tapEnable(tap: tap, enable: true) }
                } else {
                    me.handleEvent(type: type, event: event)
                }
            }
            return Unmanaged.passUnretained(event)
        }
        tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .listenOnly,
            eventsOfInterest: mask,
            callback: callback,
            userInfo: Unmanaged.passUnretained(self).toOpaque()
        )

        if let tap = tap {
            tapSource = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
            CFRunLoopAddSource(CFRunLoopGetCurrent(), tapSource, .commonModes)
            CGEvent.tapEnable(tap: tap, enable: true)
            if !isRecording && !isBusy {
                statusItem.button?.title = "◉"
                statusItem.button?.toolTip = "Voice Dictate（语音输入）"
            }
        } else {
            statusItem.button?.title = "⚠"
            statusItem.button?.toolTip = "缺少输入监控权限（仍可从菜单栏录音）"
        }
    }

    func handleEvent(type: CGEventType, event: CGEvent) {
        let flags = event.flags
        let keyCode = event.getIntegerValueField(.keyboardEventKeycode)
        let modMask: CGEventFlags = [.maskCommand, .maskControl, .maskAlternate, .maskShift]

        switch hotkeySpec {
        case .none:
            return
        case .fn:
            guard type == .flagsChanged else { return }
            let fnAlone = flags.contains(.maskSecondaryFn) && flags.intersection(modMask).isEmpty
            if fnAlone && !hotkeyPressed {
                hotkeyPressed = true
                onHotkeyDown()
            } else if !flags.contains(.maskSecondaryFn) && hotkeyPressed {
                hotkeyPressed = false
                onHotkeyUp()
            }
        case .modifierOnly(let targetCode):
            guard type == .flagsChanged, keyCode == targetCode else { return }
            let relevantFlag: CGEventFlags = {
                switch targetCode {
                case 61: return .maskAlternate
                case 54: return .maskCommand
                case 62: return .maskControl
                case 60: return .maskShift
                default: return []
                }
            }()
            let isDown = flags.contains(relevantFlag)
            if isDown && !hotkeyPressed {
                hotkeyPressed = true
                onHotkeyDown()
            } else if !isDown && hotkeyPressed {
                hotkeyPressed = false
                onHotkeyUp()
            }
        case .combo(let targetCode, let targetFlags):
            if type == .keyDown && keyCode == targetCode {
                if event.getIntegerValueField(.keyboardEventAutorepeat) != 0 { return }
                let activeMods = flags.intersection(modMask)
                if activeMods == targetFlags && !hotkeyPressed {
                    hotkeyPressed = true
                    onHotkeyDown()
                }
            } else if type == .keyUp && keyCode == targetCode && hotkeyPressed {
                hotkeyPressed = false
                onHotkeyUp()
            }
        }
    }

    func onHotkeyDown() {
        DispatchQueue.main.async {
            if self.isBusy { return }
            if self.triggerMode == "hold" {
                if !self.isRecording { self.startRecording() }
            } else {
                self.toggleRecording()
            }
        }
    }

    func onHotkeyUp() {
        DispatchQueue.main.async {
            if self.triggerMode == "hold" && self.isRecording {
                self.stopAndTranscribe()
            }
        }
    }

    func toggleRecording() {
        if isBusy { return }
        if isRecording { stopAndTranscribe() } else { startRecording() }
    }

    // MARK: - 录音与实时流式字幕

    func startRecording() {
        let url = URL(fileURLWithPath: "/tmp/voice-asr-dictate-\(UUID().uuidString).wav")
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: 16000.0,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false,
            AVLinearPCMIsBigEndianKey: false,
        ]
        do {
            let rec = try AVAudioRecorder(url: url, settings: settings)
            rec.isMeteringEnabled = true
            // 录音开始前取光标位置（此时焦点仍在用户的输入框里）；取不到则字幕显示在胶囊上方
            let caret = CaretLocator.caretRect()
            guard rec.record() else {
                hud.showNotice("无权限", detail: "无法开始录音，请检查麦克风权限", isWarning: true)
                flash("✕", "无法开始录音，请检查麦克风权限")
                return
            }
            recorder = rec
            audioURL = url
            recordingStart = Date()
            recordingGeneration += 1
            isRecording = true

            hud.showRecording(caret: caret)

            meterTimer?.invalidate()
            let mt = Timer(timeInterval: 1.0 / 30.0, repeats: true) { [weak self] _ in
                guard let self = self, let r = self.recorder, self.isRecording else { return }
                r.updateMeters()
                self.hud.updateLevel(dBFS: Double(r.averagePower(forChannel: 0)))
            }
            RunLoop.main.add(mt, forMode: .common)
            meterTimer = mt

            startStreaming(url: url)

            maxTimer?.invalidate()
            maxTimer = Timer.scheduledTimer(withTimeInterval: 120, repeats: false) { [weak self] _ in
                guard let self = self, self.isRecording else { return }
                self.flash("■", "录音超过 2 分钟，自动停止")
                self.stopAndTranscribe()
            }
            statusItem.button?.title = "●"
            statusItem.button?.toolTip = "录音中…再按快捷键结束"
        } catch {
            hud.showNotice("录音器初始化失败", isWarning: true)
            flash("✕", "录音器初始化失败")
        }
    }

    /// 第一遍：VAD 分段 + LocalAgreement-2 流式字幕（只用于显示，interim=1 不写语料）
    func startStreaming(url: URL) {
        feedTimer?.invalidate()
        feedTimer = nil
        streamSession = nil
        liveReader = nil
        guard streamingPreview else { return }

        let session = StreamingSession { [weak self] pcm, done in
            guard let self else { done(.failed); return }
            let wav = WavIO.wav(pcm)
            DispatchQueue.global(qos: .utility).async {
                switch self.postAudioData(wav, interim: true) {
                case .text(let s): done(.text(s))
                case .busy: done(.busy)
                default: done(.failed)
                }
            }
        }
        session.onDisplay = { [weak self, weak session] pieces in
            guard let self, let session, self.streamSession === session else { return }
            self.hud.updateCaption(pieces)
        }
        streamSession = session
        liveReader = LiveWavReader(url: url)

        let ft = Timer(timeInterval: 0.1, repeats: true) { [weak self] _ in self?.feedStream() }
        RunLoop.main.add(ft, forMode: .common)
        feedTimer = ft
    }

    func feedStream() {
        guard let reader = liveReader, let session = streamSession else { return }
        let new = reader.readNew()
        if !new.isEmpty { session.append(new[...]) }
    }

    func stopAndTranscribe() {
        maxTimer?.invalidate()
        maxTimer = nil
        meterTimer?.invalidate()
        meterTimer = nil
        feedTimer?.invalidate()
        feedTimer = nil
        recordingGeneration += 1

        guard let rec = recorder, let url = audioURL else { return }
        let duration = rec.currentTime
        rec.stop()
        recorder = nil
        audioURL = nil
        isRecording = false
        isBusy = true
        hud.showTranscribing()
        statusItem.button?.title = "…"
        statusItem.button?.toolTip = "识别中…"

        // 录音尾部最后一点喂进流式会话
        let session = streamSession
        if let session, let reader = liveReader {
            let tail = reader.readNew()
            if !tail.isEmpty { session.append(tail[...]) }
        }
        liveReader = nil

        // 第二遍（两遍识别）：≤ 30s 整段重解（质量最好）；> 30s 分段拼接 + 只重解最后一段（避免 5s+ 等待）
        if let session, !FinalPolicy.useFullPass(seconds: duration) {
            session.onAllFinalized = { [weak self, weak session] stitched in
                guard let self else { return }
                try? FileManager.default.removeItem(at: url)
                if self.streamSession === session { self.streamSession = nil }
                self.deliver(.text(stitched))
            }
            session.finish(sealLast: true)
            return
        }
        session?.finish(sealLast: false)

        DispatchQueue.global(qos: .userInitiated).async {
            defer { try? FileManager.default.removeItem(at: url) }

            let state = self.checkHealth()
            if state == "loading" {
                DispatchQueue.main.async {
                    self.isBusy = false
                    self.hud.showNotice("模型加载中，请稍候", isWarning: true)
                    self.flash("⏳", "模型加载中，请稍候")
                }
                return
            }
            if state == "unreachable" {
                self.kickstartOrLaunchServer()
                if !self.waitForServerReady(timeoutSeconds: 30) {
                    DispatchQueue.main.async {
                        self.isBusy = false
                        self.hud.showNotice("voice-asr 服务未就绪", isWarning: true)
                        self.flash("✕", "voice-asr 服务未就绪，请稍后再试")
                    }
                    return
                }
            }

            guard let wavData = try? Data(contentsOf: url), !wavData.isEmpty else {
                DispatchQueue.main.async {
                    self.isBusy = false
                    self.hud.showNotice("录音文件为空", isWarning: true)
                }
                return
            }

            let outcome = self.postAudioData(wavData, interim: false)
            DispatchQueue.main.async {
                if self.streamSession === session { self.streamSession = nil }
                self.deliver(outcome)
            }
        }
    }

    /// 终稿上屏：先在字幕里与流式稿逐字对齐（只有被纠正的字原地浮现），稍后粘贴到光标处
    func deliver(_ outcome: TranscribeOutcome) {
        let resetStatus = {
            self.statusItem.button?.title = self.tap == nil ? "⚠" : "◉"
            self.statusItem.button?.toolTip = "Voice Dictate（语音输入）"
        }
        switch outcome {
        case .text(let t):
            let trimmed = t.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty {
                isBusy = false
                resetStatus()
                hud.showNotice("未检测到有效语音", isWarning: true, autoHideAfter: 1.5)
                flash("○", "未检测到有效语音")
            } else {
                hud.showFinal(trimmed)
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) {
                    self.isBusy = false
                    resetStatus()
                    self.paste(trimmed)
                }
            }
        case .busy:
            isBusy = false
            resetStatus()
            hud.hide()
        case .loading:
            isBusy = false
            resetStatus()
            hud.showNotice("模型加载中，请稍候", isWarning: true)
            flash("⏳", "模型加载中，请稍候")
        case .error(let msg):
            isBusy = false
            resetStatus()
            hud.showNotice("失败", detail: msg, isWarning: true)
            flash("✕", msg)
        }
    }

    // MARK: - 网络请求

    enum TranscribeOutcome {
        case text(String)
        case busy
        case loading
        case error(String)
    }

    func checkHealth() -> String {
        var req = URLRequest(url: healthURL)
        req.timeoutInterval = 2
        let sem = DispatchSemaphore(value: 0)
        var status = "unreachable"
        session.dataTask(with: req) { data, resp, _ in
            defer { sem.signal() }
            guard (resp as? HTTPURLResponse)?.statusCode == 200,
                  let data = data,
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let s = obj["status"] as? String else { return }
            status = s
        }.resume()
        _ = sem.wait(timeout: .now() + 3)
        return status
    }

    func kickstartOrLaunchServer() {
        let uid = getuid()
        let kick = Process()
        kick.executableURL = URL(fileURLWithPath: "/bin/launchctl")
        kick.arguments = ["kickstart", "gui/\(uid)/\(launchAgentLabel)"]
        try? kick.run()
        kick.waitUntilExit()

        if kick.terminationStatus != 0 {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/bin/bash")
            p.arguments = ["-lc", "nohup \"\(startServerScript)\" >>/tmp/voice-asr.out.log 2>>/tmp/voice-asr.err.log &"]
            try? p.run()
        }
    }

    func waitForServerReady(timeoutSeconds: Int) -> Bool {
        let steps = timeoutSeconds * 2
        for _ in 0..<steps {
            if checkHealth() == "ok" { return true }
            Thread.sleep(forTimeInterval: 0.5)
        }
        return false
    }

    func postAudioData(_ wavData: Data, interim: Bool) -> TranscribeOutcome {
        let boundary = "----VoiceDictate\(UUID().uuidString)"
        var body = Data()
        func append(_ s: String) { body.append(s.data(using: .utf8)!) }

        var fields = [("response_format", "json")]
        if !languageCode.isEmpty {
            fields.append(("language", languageCode))
        }
        if interim {
            fields.append(("interim", "1"))
        }

        for (name, value) in fields {
            append("--\(boundary)\r\n")
            append("Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n")
            append("\(value)\r\n")
        }
        append("--\(boundary)\r\n")
        append("Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n")
        append("Content-Type: audio/wav\r\n\r\n")
        body.append(wavData)
        append("\r\n--\(boundary)--\r\n")

        var req = URLRequest(url: transcribeURL)
        req.httpMethod = "POST"
        req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        req.httpBody = body
        req.timeoutInterval = interim ? 12 : 120

        let sem = DispatchSemaphore(value: 0)
        var outcome = TranscribeOutcome.error("请求超时")
        session.dataTask(with: req) { data, resp, err in
            defer { sem.signal() }
            if let err = err {
                outcome = .error("连接失败: \(err.localizedDescription)")
                return
            }
            let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
            if code == 503 {
                outcome = .loading
                return
            }
            guard code == 200,
                  let data = data,
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                outcome = .error("识别服务返回异常 (\(code))")
                return
            }
            if (obj["busy"] as? Bool) == true {
                outcome = .busy
                return
            }
            outcome = .text((obj["text"] as? String) ?? "")
        }.resume()
        _ = sem.wait(timeout: .now() + (interim ? 14 : 125))
        return outcome
    }

    // MARK: - 粘贴文本到光标处

    func paste(_ text: String) {
        guard AXIsProcessTrusted() else {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(text, forType: .string)
            hud.showNotice("已复制", detail: "已复制到剪贴板，请开启辅助功能以自动粘贴", isWarning: true, autoHideAfter: 2.6)
            flash("✓", "已复制到剪贴板，请开启辅助功能")
            return
        }
        let pb = NSPasteboard.general
        let saved = pb.pasteboardItems?.first?.data(forType: .string)
        pb.clearContents()
        pb.setString(text, forType: .string)

        DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) {
            let src = CGEventSource(stateID: .hidSystemState)
            let vKey: CGKeyCode = 9 // kVK_ANSI_V
            let down = CGEvent(keyboardEventSource: src, virtualKey: vKey, keyDown: true)
            let up = CGEvent(keyboardEventSource: src, virtualKey: vKey, keyDown: false)
            down?.flags = .maskCommand
            up?.flags = .maskCommand
            down?.post(tap: .cghidEventTap)
            up?.post(tap: .cghidEventTap)

            DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) {
                if let saved = saved {
                    pb.clearContents()
                    pb.setData(saved, forType: .string)
                }
            }
        }
        hud.showDone(autoHideAfter: 0.9)
        flash("✓", "已粘贴")
    }

    func flash(_ symbol: String, _ tip: String) {
        statusItem.button?.title = symbol
        statusItem.button?.toolTip = tip
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.8) {
            guard !self.isRecording && !self.isBusy else { return }
            self.statusItem.button?.title = self.tap == nil ? "⚠" : "◉"
            self.statusItem.button?.toolTip = "Voice Dictate（语音输入）"
        }
    }

    func notify(_ message: String) {
        let alert = NSAlert()
        alert.messageText = "Voice Dictate"
        alert.informativeText = message
        alert.alertStyle = .informational
        alert.addButton(withTitle: "好")
        NSApp.activate(ignoringOtherApps: true)
        alert.runModal()
    }

    // MARK: - 菜单动作

    @objc func toggleFromMenu() { toggleRecording() }

    @objc func openSettingsWindow() {
        settingsController.show()
    }

    @objc func checkPermissions() {
        let mic = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
        let ax = AXIsProcessTrusted()
        let listen = CGPreflightListenEventAccess()
        let msg = """
        麦克风权限：\(mic ? "已授权 ✓" : "未授权 ✕")
        辅助功能权限（自动粘贴）：\(ax ? "已授权 ✓" : "未授权 ✕")
        输入监控权限（全局快捷键）：\(listen ? "已授权 ✓" : "未授权 ✕")

        如有未授权项，请在「系统设置 → 隐私与安全性」中勾选 Voice Dictate。
        """
        notify(msg)
        if !ax { requestAccessibilityPrompt() }
        if !listen { requestInputMonitoring() }
    }

    @objc func openAccessibilitySettings() {
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")!)
    }

    @objc func openInputMonitoringSettings() {
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent")!)
    }

    @objc func openMicSettings() {
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")!)
    }

    @objc func quit() { NSApp.terminate(nil) }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.accessory)
app.run()
