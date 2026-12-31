/* Speech recognition and synthesis with small RLX models, for iOS and Android apps.
 *
 * A call that fails returns NULL or false; rlx_speech_last_error() says why. Free
 * returned strings with rlx_speech_free_string(). One thread at a time per handle.
 * Calls block: keep them off the main thread. Written by hand from src/lib.rs. */
#ifndef RLX_SPEECH_H
#define RLX_SPEECH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RlxAsr RlxAsr;
typedef struct RlxTts RlxTts;

/* The last failure on this thread, "" if none; valid until the next one. */
const char *rlx_speech_last_error(void);
void rlx_speech_free_string(char *s);

/* model: "tinyasr", "earlybird", "kirinki" or "miskal". dir: the model's files. device: "cpu" (NULL),
 * "metal" or "vulkan", if built in. */
RlxAsr *rlx_asr_open(const char *model, const char *dir, const char *device);
void rlx_asr_close(RlxAsr *asr);
/* The text of a whole recording: n samples, 16 kHz mono, -1..1. */
char *rlx_asr_transcribe(RlxAsr *asr, const float *pcm, size_t n);
/* The next n samples of live audio. *fixed: text that will not change any more.
 * *tentative: the current guess, to be put directly after it. Free both. Either pointer may be NULL. */
bool rlx_asr_push(RlxAsr *asr, const float *pcm, size_t n, char **fixed, char **tentative);
/* End the live audio: its final text. The next push starts anew. */
char *rlx_asr_finish(RlxAsr *asr);

/* model: "phonon", "tiny-voca", "paradee" or "chibi-tts". device: also "coreml" for phonon and paradee. */
RlxTts *rlx_tts_open(const char *model, const char *dir, const char *device);
void rlx_tts_close(RlxTts *tts);
uint32_t rlx_tts_sample_rate(const RlxTts *tts);
size_t rlx_tts_voice_count(const RlxTts *tts);
/* Voice i, 0 being the default. Owned by the handle: do not free. */
const char *rlx_tts_voice(const RlxTts *tts, size_t i);
/* Receives n samples, valid during the call. Return false to stop. */
typedef bool (*RlxTtsBlock)(const float *pcm, size_t n, void *user);
/* Speak text; voice NULL is the default. on_block runs on the calling thread, with
 * each block as soon as it is made, and must not use tts. */
bool rlx_tts_speak(RlxTts *tts, const char *text, const char *voice, RlxTtsBlock on_block,
                   void *user);

#ifdef __cplusplus
}
#endif
#endif
