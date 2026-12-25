/* The C interface end to end, on the desktop:
 *   cargo build --release -p rlx-speech-ffi
 *   cc crates/rlx-speech-ffi/examples/speech.c -Icrates/rlx-speech-ffi/include \
 *      -Ltarget/release -lrlx_speech_ffi -lm -o speech
 *   LD_LIBRARY_PATH=target/release ./speech asr earlybird <model dir> <16 kHz mono PCM16 wav>
 *   LD_LIBRARY_PATH=target/release ./speech tts paradee <model dir> "Some text" out.raw */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rlx_speech.h"

static int fail(const char *what) {
    fprintf(stderr, "%s: %s\n", what, rlx_speech_last_error());
    return 1;
}

static bool to_file(const float *pcm, size_t n, void *user) {
    return fwrite(pcm, sizeof *pcm, n, user) == n;
}

/* Seeks to the samples of a 16 kHz mono 16-bit WAV file and returns how many there are. */
static size_t find_samples(FILE *f) {
    unsigned char head[8];
    fseek(f, 12, SEEK_SET);
    while (fread(head, 1, 8, f) == 8) {
        size_t size = head[4] | (size_t)head[5] << 8 | (size_t)head[6] << 16 | (size_t)head[7] << 24;
        if (!memcmp(head, "data", 4)) return size / 2;
        fseek(f, (long)(size + size % 2), SEEK_CUR);
    }
    return 0;
}

static int asr(const char *model, const char *dir, const char *wav) {
    RlxAsr *m = rlx_asr_open(model, dir, NULL);
    if (!m) return fail("open");
    FILE *f = fopen(wav, "rb");
    if (!f) return perror(wav), 1;
    size_t n = find_samples(f);
    short *raw = malloc(n * sizeof *raw);
    float *pcm = malloc(n * sizeof *pcm);
    n = fread(raw, sizeof *raw, n, f);
    fclose(f);
    for (size_t i = 0; i < n; i++) pcm[i] = raw[i] / 32768.0f;

    char *text = rlx_asr_transcribe(m, pcm, n);
    if (!text) return fail("transcribe");
    printf("whole:    %s\n", text);
    rlx_speech_free_string(text);

    for (size_t at = 0; at < n; at += 1280) { /* 80 ms, as a microphone delivers it */
        char *fixed, *tentative;
        if (!rlx_asr_push(m, pcm + at, n - at < 1280 ? n - at : 1280, &fixed, &tentative))
            return fail("push");
        rlx_speech_free_string(fixed);
        rlx_speech_free_string(tentative);
    }
    text = rlx_asr_finish(m);
    if (!text) return fail("finish");
    printf("streamed: %s\n", text);
    rlx_speech_free_string(text);
    free(raw);
    free(pcm);
    rlx_asr_close(m);
    return 0;
}

static int tts(const char *model, const char *dir, const char *text, const char *out) {
    RlxTts *m = rlx_tts_open(model, dir, NULL);
    if (!m) return fail("open");
    for (size_t i = 0; i < rlx_tts_voice_count(m); i++) printf("voice %s\n", rlx_tts_voice(m, i));
    FILE *f = fopen(out, "wb");
    if (!f) return perror(out), 1;
    if (!rlx_tts_speak(m, text, NULL, to_file, f)) return fail("speak");
    printf("%.2f s at %u Hz, 32-bit float samples\n", ftell(f) / 4.0 / rlx_tts_sample_rate(m),
           rlx_tts_sample_rate(m));
    fclose(f);
    rlx_tts_close(m);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 5 && !strcmp(argv[1], "asr")) return asr(argv[2], argv[3], argv[4]);
    if (argc == 6 && !strcmp(argv[1], "tts")) return tts(argv[2], argv[3], argv[4], argv[5]);
    fprintf(stderr, "usage: speech asr <model> <dir> <wav> | tts <model> <dir> <text> <out.raw>\n");
    return 2;
}
