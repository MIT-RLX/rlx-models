// Speech recognition and synthesis on the phone with small RLX models.
package org.rlx.speech

import java.io.Closeable

/** What a recognizer has heard so far: [fixed] no longer changes, [tentative], to be put directly after it, may. */
data class Transcript(val fixed: String, val tentative: String)

/**
 * Speech to text from 16 kHz mono samples in -1..1. [model] is "tinyasr",
 * "earlybird", "kirinki" or "miskal", [dir] a directory with its files, [device] "cpu" or "vulkan".
 * Calls block and run one at a time; keep them off the main thread.
 */
class Recognizer @JvmOverloads constructor(model: String, dir: String, device: String = "cpu") : Closeable {
    private var handle = Native.asrOpen(model, dir, device)

    /** The text of a whole recording. */
    @Synchronized
    fun transcribe(pcm: FloatArray): String = Native.asrTranscribe(handle, pcm)

    /** The next piece of live audio, of any length. */
    @Synchronized
    fun push(pcm: FloatArray): Transcript = Native.asrPush(handle, pcm).let { Transcript(it[0], it[1]) }

    /** End the live audio: its final text. The next [push] starts anew. */
    @Synchronized
    fun finish(): String = Native.asrFinish(handle)

    @Synchronized
    override fun close() {
        Native.asrClose(handle)
        handle = 0
    }
}

/** Text to speech. [model] is "phonon", "tiny-voca", "paradee" or "chibi-tts"; see [Recognizer]. */
class Synthesizer @JvmOverloads constructor(model: String, dir: String, device: String = "cpu") : Closeable {
    private var handle = Native.ttsOpen(model, dir, device)

    /** Samples a second. */
    val sampleRate: Int = Native.ttsSampleRate(handle)

    /** Voice names; the first is the default. */
    val voices: List<String> = Native.ttsVoices(handle).toList()

    /**
     * Speak [text], handing [onBlock] each block of mono samples as soon as it is made,
     * on this thread. Return false from it to stop. Do not use this object in it.
     */
    @Synchronized
    fun speak(text: String, voice: String? = null, onBlock: (FloatArray) -> Boolean) =
        Native.ttsSpeak(handle, text, voice, Native.Sink { onBlock(it) })

    /** All of [text] as samples. */
    fun speak(text: String, voice: String? = null): FloatArray {
        val blocks = ArrayList<FloatArray>()
        speak(text, voice) { blocks.add(it) }
        val out = FloatArray(blocks.sumOf { it.size })
        var at = 0
        for (b in blocks) {
            b.copyInto(out, at)
            at += b.size
        }
        return out
    }

    @Synchronized
    override fun close() {
        Native.ttsClose(handle)
        handle = 0
    }
}

/** src/android.rs */
internal object Native {
    init {
        System.loadLibrary("rlx_speech_ffi")
    }

    fun interface Sink {
        fun block(pcm: FloatArray): Boolean
    }

    @JvmStatic external fun asrOpen(model: String, dir: String, device: String?): Long
    @JvmStatic external fun asrClose(handle: Long)
    @JvmStatic external fun asrTranscribe(handle: Long, pcm: FloatArray): String
    @JvmStatic external fun asrPush(handle: Long, pcm: FloatArray): Array<String>
    @JvmStatic external fun asrFinish(handle: Long): String
    @JvmStatic external fun ttsOpen(model: String, dir: String, device: String?): Long
    @JvmStatic external fun ttsClose(handle: Long)
    @JvmStatic external fun ttsSampleRate(handle: Long): Int
    @JvmStatic external fun ttsVoices(handle: Long): Array<String>
    @JvmStatic external fun ttsSpeak(handle: Long, text: String, voice: String?, sink: Sink)
}
