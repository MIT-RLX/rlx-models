# rlx-speech-ffi

The small speech models of [`rlx-speech`](../rlx-speech/README.md) for phone apps: a C interface
([`include/rlx_speech.h`](include/rlx_speech.h)), a Swift package and a Kotlin library.

**Not run on a phone yet.** The C interface was run with all five models on x86-64 Linux
([`examples/speech.c`](examples/speech.c)). For Android (arm64) the library links with NDK r27c, 15 MB
stripped with every model, and is aligned for devices with 16 KB pages. For iOS the Rust code
type-checks. The Swift and Kotlin files and the two packaging scripts have not been compiled or run.

A model is opened from a directory with its files; `node ../rlx-speech-web/web/fetch.mjs <model>
<dir>` downloads them. Ship them in the app or fetch them on first use.

## iOS and macOS

```bash
crates/rlx-speech-ffi/scripts/build-xcframework.sh   # needs Xcode
```

Then add `crates/rlx-speech-ffi/swift` as a local package (Swift 5.10, Xcode 15.3 or later). The
library is arm64 only, so an app that also builds for Intel Macs or their simulators must exclude
`x86_64`.

```swift
import RlxSpeech

let asr = try Recognizer(model: "earlybird", directory: modelURL)
let heard = try await asr.push(samples)          // 16 kHz mono; heard.fixed, heard.tentative
let text = try await asr.finish()

let tts = try Synthesizer(model: "paradee", directory: voiceURL)
try await tts.speak("Hello there.", voice: tts.voices[0]) { block in
    continuation.yield(block)                    // an AsyncStream's; not on the main thread
    return true                                  // false stops
}
```

## Android

```bash
crates/rlx-speech-ffi/scripts/build-android.sh       # needs the NDK and cargo-ndk
```

Then include `crates/rlx-speech-ffi/android` as a library module. It uses the app's versions of the
Android and Kotlin plugins, which the app's root build must name.

```kotlin
Recognizer("earlybird", dir.path).use { asr ->
    val heard = asr.push(samples)                    // heard.fixed, heard.tentative
    val text = asr.finish()
}
Synthesizer("paradee", voiceDir.path).use { tts ->
    tts.speak("Hello there.", tts.voices[0]) { block -> track.write(block, 0, block.size, WRITE_BLOCKING) > 0 }
}
```

Calls block: keep them off the main thread. Loading in Swift blocks too.

An app rarely needs every model: `--no-default-features --features earlybird,paradee` after either
script. `metal` and `vulkan` add those backends for the `device` argument, and `coreml` its own for phonon
and paradee, the only two that accept it. The models were not tried on any of them.

RLX's model crates and this one are GPL-3.0-only, which app stores and closed apps may not be able
to accept; the weights have licences of their own.
