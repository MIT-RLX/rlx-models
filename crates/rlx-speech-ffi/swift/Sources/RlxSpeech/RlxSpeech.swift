// Speech recognition and synthesis on the device with small RLX models.
import Foundation
import RlxSpeechFFI

/// Why a call failed.
public struct SpeechError: Error, LocalizedError {
    public let message: String
    public var errorDescription: String? { message }

    /// The last failure on this thread.
    fileprivate static var last: SpeechError {
        SpeechError(message: String(cString: rlx_speech_last_error()))
    }
}

private func take(_ s: UnsafeMutablePointer<CChar>) -> String {
    defer { rlx_speech_free_string(s) }
    return String(cString: s)
}

/// What a recognizer has heard so far.
public struct Transcript: Equatable, Sendable {
    /// Text that later audio no longer changes.
    public let fixed: String
    /// The current guess at what follows it, to be put directly after it.
    public let tentative: String
}

/// Speech to text from 16 kHz mono samples in -1...1. An actor, so that calls run one
/// at a time and off the main thread.
public actor Recognizer {
    // Freed in `deinit`, when nothing else can use it.
    private nonisolated(unsafe) let handle: OpaquePointer

    /// `model` is "tinyasr", "earlybird", "kirinki" or "miskal", `directory` holds its files, `device` is
    /// "cpu", or "metal" in a build with it. Loading blocks: call it off the main thread.
    public init(model: String, directory: URL, device: String = "cpu") throws {
        guard let h = rlx_asr_open(model, directory.path, device) else { throw SpeechError.last }
        handle = h
    }

    deinit { rlx_asr_close(handle) }

    /// The text of a whole recording.
    public func transcribe(_ pcm: [Float]) throws -> String {
        guard let s = rlx_asr_transcribe(handle, pcm, pcm.count) else { throw SpeechError.last }
        return take(s)
    }

    /// The next piece of live audio, of any length.
    public func push(_ pcm: [Float]) throws -> Transcript {
        var fixed: UnsafeMutablePointer<CChar>?
        var tentative: UnsafeMutablePointer<CChar>?
        guard rlx_asr_push(handle, pcm, pcm.count, &fixed, &tentative), let fixed, let tentative
        else { throw SpeechError.last }
        return Transcript(fixed: take(fixed), tentative: take(tentative))
    }

    /// End the live audio: its final text. The next `push` starts anew.
    public func finish() throws -> String {
        guard let s = rlx_asr_finish(handle) else { throw SpeechError.last }
        return take(s)
    }
}

/// Text to speech.
public actor Synthesizer {
    private nonisolated(unsafe) let handle: OpaquePointer
    /// Samples a second.
    public nonisolated let sampleRate: Double
    /// Voice names; the first is the default.
    public nonisolated let voices: [String]

    /// `model` is "phonon", "tiny-voca", "paradee" or "chibi-tts"; otherwise as `Recognizer`.
    /// In a build with it, "coreml" is accepted for "phonon" and "paradee".
    public init(model: String, directory: URL, device: String = "cpu") throws {
        guard let h = rlx_tts_open(model, directory.path, device) else { throw SpeechError.last }
        handle = h
        sampleRate = Double(rlx_tts_sample_rate(h))
        voices = (0..<rlx_tts_voice_count(h)).compactMap { rlx_tts_voice(h, $0).map(String.init(cString:)) }
    }

    deinit { rlx_tts_close(handle) }

    /// Speak `text`, handing `onBlock` each block of mono samples as soon as it is made.
    /// Return false from it to stop. It runs on this actor, not on the main thread.
    public func speak(
        _ text: String, voice: String? = nil, onBlock: @Sendable ([Float]) -> Bool
    ) throws {
        try run(text, voice, onBlock)
    }

    private func run(_ text: String, _ voice: String?, _ onBlock: ([Float]) -> Bool) throws {
        let ok = withoutActuallyEscaping(onBlock) { onBlock -> Bool in
            var sink = onBlock
            return withUnsafeMutablePointer(to: &sink) { p in
                rlx_tts_speak(handle, text, voice, { pcm, n, user in
                    let sink = user!.assumingMemoryBound(to: (([Float]) -> Bool).self)
                    return sink.pointee(Array(UnsafeBufferPointer(start: pcm, count: n)))
                }, p)
            }
        }
        if !ok { throw SpeechError.last }
    }

    /// All of `text` as samples.
    public func speak(_ text: String, voice: String? = nil) throws -> [Float] {
        var out: [Float] = []
        try run(text, voice) {
            out += $0
            return true
        }
        return out
    }
}
