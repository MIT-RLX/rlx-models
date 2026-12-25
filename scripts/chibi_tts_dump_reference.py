#!/usr/bin/env python3
"""Reference values for rlx-chibi-tts, from the authors' own code.

Needs torch, numpy, safetensors, soundfile and three source trees in one folder:
  github.com/simulacra-inc/chibi-tts      at 3434ee5d6ce0ce844a524ae7e73387c321b34867
  github.com/simulacra-inc/chibi-yomi     at ed5ebba7e4efe26f8cc51f1da48443aa7d1a0b49
  github.com/simulacra-inc/chibi-runtime  at bb96ae281328cd475a12f19dbeff5b04fd86e46e (reads the GGUF files)

  chibi_tts_dump_reference.py --code DIR fixture OUT.safetensors
      tiny random models with their inputs and outputs, for the offline tests
  chibi_tts_dump_reference.py --code DIR real CHECKPOINTS OUT_DIR [TEXTS ...]
      CHECKPOINTS holds chibi-tts/ and chibi-yomi/ as published. Writes, for the float, int8 and int4 weights,
      readings-*.json and speech-*.safetensors. The quantized files are widened to float32 and run by the same code.
      TEXTS are files with one text a line, added to the ones below.
  chibi_tts_dump_reference.py --code DIR speak CHECKPOINTS PRECISION TEXTS OUT_DIR
      a 24 kHz WAV of every line of TEXTS in every voice, NUMBER-VOICE.wav
"""

import argparse
import json
import math
import os
from pathlib import Path
import sys

TEXTS = """
こんにちは。
今日はいい天気ですね。
おはようございます。今日も一日頑張りましょう！
東京都渋谷区で、午後三時に待ち合わせをしました。
彼は「行こう！」と言って、走り出した。
橋の端を箸を持って走る。
雨が降っているので、傘を持っていってください。
お母さんは、台所で料理をしています。
昨日、友達と映画を見に行きました。
この本はとても面白かったです。
人気のない路地裏で、猫が一匹眠っていた。
彼女の人気は、衰えることを知らない。
上手な絵を描くには、毎日の練習が大切だ。
舞台の上手から役者が登場した。
市場で新鮮な魚を買った。
株式市場は今日も値下がりした。
一日中雨だった。
四月一日は、エイプリルフールです。
二十日に会いましょう。
二〇二六年十二月二十四日、木曜日。
2026年12月24日の午前9時30分に出発します。
気温は-3.5℃まで下がる見込みです。
荷物の重さは12kgで、長さは150cmです。
電圧は12kVで、電流は500mAです。
時速120kmで走る新幹線。
この部屋は25㎡あります。
会費は3,500円です。
合計は１２３４円になります。
値段は¥1,980（税込）です。
100%の力を出し切った。
降水確率は30％です。
3人の子供と5匹の犬がいる。
1本、2本、3本、4本、5本、6本、7本、8本、9本、10本。
一人、二人、三人、四人。
第1回大会は1998年に開催された。
電話番号は03-1234-5678です。
郵便番号150-0002、渋谷区渋谷2-21-1。
円周率は約3.14159です。
確率は1/3です。
午後5:45の電車に乗ります。
１．５倍に拡大してください。
第二次世界大戦は1945年に終わった。
人口は約1億2千万人です。
0.05パーセントの違いです。
変更をpushしました！
GitHubにpull requestを送ってください。
Thank youと言って、彼は笑った。
新しいiPhoneを買いました。
WindowsとLinuxの両方で動きます。
Pythonでプログラムを書く。
AIの技術が進歩している。
NHKのニュースを見た。
USBメモリをパソコンに差す。
CEOがプレゼンをした。
Wi-Fiのパスワードを教えてください。
Tシャツを3枚買った。
DNAを調べる。
このappはbeta版です。
Machine learningのmodelをtrainingする。
Zürichに行ったことがありますか？
Caféで会いましょう。
詳しくはhttps://example.com/をご覧ください。
Hello world!
I love you.
COVID-19の影響で、イベントは中止になりました。
5Gのスマートフォンと4Kテレビ。
Wi‑Fi 6Eに対応した、USB Type-Cの製品。
え？本当に？
何！？信じられない！
ちょっと待って…どういうこと？
うーん、難しいなあ。
あー、そうなんだ。
すごーい！
はっはっは、愉快だ。
きゃっ、びっくりした。
ねえねえ、聞いて聞いて。
マジで？ヤバくない？
お疲れ様でした。
承知いたしました。確認の上、ご連絡いたします。
大変申し訳ございませんが、本日は休業日でございます。
ヴァイオリンの音色が美しい。
シェフのおすすめはフィッシュ＆チップスです。
ウィーンでオーケストラの演奏を聴いた。
ティラノサウルスとトリケラトプス。
デュエットを歌う。
東京タワーとスカイツリー、どっちが好き？
生麦生米生卵。
隣の客はよく柿食う客だ。
すもももももももものうち。
庭には二羽鶏がいる。
裏庭には二羽、庭には二羽、鶏がいる。
貴社の記者が汽車で帰社した。
大人気の大人気ないキャラクター。
今日中に、今日の議事録を提出してください。
日本一の富士山に登った。
日本橋と日本橋。
行った先で、会議を行った。
辛いカレーを食べて、辛い思いをした。
明日は明日の風が吹く。
私は、明後日、京都へ行きます。
北海道、青森県、岩手県、宮城県、秋田県。
和歌山県の白浜町で、温泉に入った。
源氏物語は紫式部によって書かれた。
量子コンピュータの誤り訂正符号について議論する。
光合成により、二酸化炭素と水から有機物が作られる。
経済産業省は、新たなエネルギー政策を発表した。
憲法第九条の解釈をめぐって、国会で論戦が続いている。
「はい」と答えた。（でも、本当は違った。）
A、B、Cの中から選んでください。
①を押してから、②を回す。
温度を20〜25度に保つ。
営業時間：10時〜19時
材料・道具・手順の順に説明します。
☆本日限定☆全品半額♪
😀楽しかったね😀
（笑）
...
ｶﾀｶﾅとＡＢＣ。
㈱ヤマダと㍿タナカ
一文目。二文目！三文目？「四文目。」五文目
とても長い文章を読むときには、息継ぎの位置が大切であり、適切な場所で区切らなければ、聞いている人は内容を理解することが難しくなってしまうので、話し手は常に聞き手のことを考えながら話す必要がある。
"""

SPEECH = [
    # text, voice, speed, pitch shift, pitch range, seed
    ("こんにちは。", 0, 1.0, 0.0, 1.0, 0),
    ("今日はいい天気ですね。", 1, 1.0, 0.0, 1.0, 0),
    ("東京都渋谷区で、午後三時に待ち合わせをしました。", 0, 1.0, 0.0, 1.0, 1),
    ("お母さんは、台所で料理をしています。", 1, 1.3, 0.1, 1.6, 2),
    ("ちょっと待って、どういうこと？", 0, 0.7, -0.15, 0.0, 3),
    ("量子コンピュータの誤り訂正符号について議論する。", 1, 1.0, 0.0, 1.0, 4),
    ("経済産業省は、新たなエネルギー政策を発表した。", 0, 2.0, 0.0, 1.0, 5),
]


# Text around the models: what sentences and a reading's symbols are, without any weights.
CUT = [
    "一文目。二文目！三文目？「四文目。」五文目", "彼は「行こう！」と言って、走った…！？次。", "１．５倍．次", "1．x．２", "...", "（笑）。はい",
    "改行の\nある文\r\n\t三　行 目 ", "「あ。", "あ」。い", "😀。はい。😀", "終わり、", "終わり」", "終わり。」", " ", "①。②",
]  # fmt: skip
WORDS = [("push", "プッシュ"), ("pull request", "プルリクエスト"), ("Thank you", "サンキュー"), ("model", "モデル")]
UNITS = [
    "12kgと150 cm、3Kg", "12kV 5km/h 5km2", "変更をpushしPUSH、pushedとpüsh", "pull  requestとpull-requestとThank you", "１２ｋｇ㌔", "model model",
    "x5kg5", "ｶﾞ㎏",
]  # fmt: skip
SAID = [
    # the sentence, its marked reading, the moras (counted from 0) said as long vowels
    ("今日は。", "キョ'ーワ", [1]), ("橋?", "ハ'シ", []), ("端!", "ハシ", []), ("です、", "オオサカデ'ス", []), ("東京、駅", "トウキョウ_エ'キ", [1, 3]),
    ("好き「はい」", "スキ'/ハ'イ", []), ("学生", "ガクセイ'", [3]), ("ンー", "アンー/ッテ'ンキ", []), ("北へ行く。", "キタエ/イク", []), ("a_", "シチシ'タ", []),
    ("視聴", "シチョウ/フクシ/ヒヒ", []), ("ヴァ", "ヴァ'イオリン/クヮ/ティ", []), ("つつ!?", "ツツク'/スス", []),
]  # fmt: skip


def utterance(torch, model, ids, stress, voice, speed, shift, spread, seed):
    """Every value compared by the tests, for one utterance."""
    from chibi_tts.infer import synthesize

    heads = {}
    hooks = [
        getattr(model.vocoder, name).register_forward_hook(lambda _, __, y, name=name: heads.__setitem__(name, y[0]))
        for name in ("harmonic", "noise")
    ]
    out = synthesize(model, torch.tensor([ids]), torch.tensor([stress]), torch.tensor([voice]), torch.tensor([len(ids)]),
                     speed, shift, seed, spread)  # fmt: skip
    for hook in hooks:
        hook.remove()
    return {
        "ids": torch.tensor(ids, dtype=torch.float32),
        "stress": torch.tensor(stress, dtype=torch.float32),
        "options": torch.tensor([voice, speed, shift, spread, seed], dtype=torch.float32),
        "durations": out["durations"][0].float(),
        "prosody": out["prosody"][0].contiguous(),
        "harmonic": heads["harmonic"].contiguous(),
        "noise": heads["noise"].contiguous(),
        "audio": out["wave"][0].contiguous(),
    }


def logits(torch, reader, text):
    """The reading model's logits: a row a slot, and a row a mora of the three accent heads."""
    kept = {}
    hook = reader.model.out.register_forward_hook(lambda _, __, y: kept.__setitem__("kana", y[0]))
    with torch.no_grad():
        ids, mask = reader.char_ids([text])
        memory = reader.encode(ids, mask)
        kanas = reader.decode_kana(*reader.kana_log_probs(memory, mask))
        mora_ids, mora_mask, moras = reader.mora_ids(kanas)
        accent = torch.cat(reader.accent(mora_ids, mora_mask, memory, mask), dim=-1)[0]
    hook.remove()
    return kept["kana"].contiguous(), moras[0], accent.contiguous()


def fixture(out):
    import torch
    from safetensors.torch import save_file
    from chibi_tts import text as spoken
    from chibi_tts.config import Config
    from chibi_tts.model import ChibiTTS
    from chibi_yomi import text as written
    from chibi_yomi.infer import Reader
    from chibi_yomi.model import ChibiYomi

    torch.manual_seed(29)
    config = Config(
        voices=("one", "two"), phase_noise=(0.0, 0.8), phase_noise_smooth=1, phase_noise_start=100.0, channels=32, heads=2,
        feedforward=32, kernel=5, encoder_layers=1, prosody_layers=1, acoustic_layers=1, predictor_channels=32, cep_causal=12,
        cep_anti=4, noise_cep=8, max_frames=600, max_tokens=80,
    )  # fmt: skip
    model = ChibiTTS(config).eval()
    with torch.no_grad():
        for head in (model.vocoder.harmonic, model.vocoder.noise):
            head.weight.normal_(std=0.03)
        model.duration.out.weight.normal_(std=0.1)
        model.duration.out.bias.copy_(torch.tensor([math.log1p(4), 0.3]))
    tensors = {f"tts.{k}": v.contiguous() for k, v in model.state_dict().items()}
    symbols = "<bos> k o N n i ch i w a <sp> s u k i _ d e s u ? <eos>".split()
    pitch = [0, 1, 1, 2, 2, 2, 2, 2, 2, 2, 0, 1, 1, 3, 3, 0, 3, 3, 1, 1, 0, 0]
    _, ids, stress = spoken.model_input(symbols, pitch)
    cases = [(0, 1.0, 0.0, 1.0), (1, 0.6, 0.2, 1.8), (1, 2.5, -0.1, 0.0)]
    for i, (voice, speed, shift, spread) in enumerate(cases):
        for name, value in utterance(torch, model, ids, stress, voice, speed, shift, spread, 5 + i).items():
            tensors[f"case{i}.{name}"] = value

    chars = ["<pad>", "<unk>"] + sorted(set("今日はいい天気ですね。?"))
    yomi = dict(d=32, emb=32, layers=1, slot_layers=1, heads=2, ff=32, k=3, max_chars=24, accent_layers=1, accent_ff=32,
                accent_max_moras=80, activation="relu", layer_norm_eps=1e-5, dropout=0.1, layout=written.LAYOUT,
                chars=chars, tokens=["<blank>"] + list("アイウエオカキャンッー"), moras=["<pad>", "<unk>", "ア", "イ", "ウ", "キャ", "ン"],
                boundaries=written.BOUNDARIES)  # fmt: skip
    network = ChibiYomi.from_config(yomi).eval()
    with torch.no_grad():
        network.out.bias[0] = -1.0
    tensors.update({f"yomi.{k}": v.contiguous() for k, v in network.state_dict().items()})
    reader = Reader(yomi, network.state_dict())
    texts = ["今日はいい天気ですね。", "謎?", "今日は今日はいい天気いい天気です。"]
    moras = []
    for i, text in enumerate(texts):
        kana, said, accent = logits(torch, reader, text)
        tensors.update({f"text{i}.kana": kana, f"text{i}.accent": accent})
        moras.append(said)
    for word, kana in WORDS:
        reader.add_word(word, kana)
    said = []
    for text, tokens, longs in SAID:
        count = len(written.split_moras("".join(c for c in tokens if c not in "'/_")))
        symbols, pitch = written.layer1(text, tokens, [i in longs for i in range(count)])
        said.append([text, tokens, longs, *spoken.model_input(symbols, pitch)[1:]])
    rules = {
        "sentences": [[t, spoken.sentences(spoken.finished(t))] for t in CUT],
        "shorter": [[t, spoken.shorter(t)] for t in ("あ、い，う", "あいうえお", "あい", "あい、")],
        "words": WORDS,
        "prepared": [[t, reader.prepare(t)] for t in UNITS],
        "said": said,
    }
    card = {"model": "chibi-tts", "input": spoken.identity(), **config.to_dict()}
    metadata = {"tts": card, "yomi": {"model": "chibi-yomi", **yomi}, "texts": texts, "moras": moras, "rules": rules}
    save_file(tensors, out, {k: json.dumps(v, ensure_ascii=False) for k, v in metadata.items()})
    print(f"{out}: {os.path.getsize(out)} bytes")


def load(checkpoints, precision):
    """(the voice, the reader) with the weights of one of the published files."""
    import torch
    from chibi_reference import gguf, quant
    from chibi_tts import infer
    from chibi_tts.text import reader

    voice = infer.load(checkpoints / "chibi-tts")
    yomi = reader(checkpoints / "chibi-yomi", checkpoints / "chibi-yomi" / "words.tsv")
    if precision != "float":
        for name, network in (("chibi-tts", voice), ("chibi-yomi", yomi.model)):
            _, stored = gguf.read(checkpoints / name / "chibi-runtime" / f"{name}-{precision}.gguf")
            state = network.state_dict()
            assert set(state) == set(stored)
            for key, (shape, kind, raw) in stored.items():
                value = torch.from_numpy(quant.dequantized(kind, raw, shape).copy())
                want = state[key].shape
                if key.startswith("duration.conv") and len(want) == 3:  # [out, (tap, in)] in the file
                    value = value.reshape(want[0], want[2], want[1]).transpose(1, 2)
                state[key] = value.reshape(want).contiguous()
            network.load_state_dict(state)
    return voice, yomi


def real(checkpoints, out, files):
    import torch
    from safetensors.torch import save_file
    from chibi_tts.text import finished, model_input, sentences
    from chibi_yomi import NothingToRead

    out.mkdir(parents=True, exist_ok=True)
    texts = [t for t in TEXTS.splitlines() if t]
    texts += ["改行の\nある文章です", f"１行目。\r\n{chr(0x3000)}２行目{chr(0xFEFF)}。", "あ" * 40]
    texts += [t for f in files for t in f.read_text(encoding="utf-8").splitlines() if t.strip()]
    for precision in ("float", "int8", "int4"):
        voice, yomi = load(checkpoints, precision)
        rows, failed = [], 0
        for text in texts:
            row = {"text": text, "sentences": sentences(finished(text)), "read": []}
            for sentence in row["sentences"]:
                read = {"text": yomi.prepare(sentence)}
                try:
                    r = yomi.read(sentence)
                    ids, stress = model_input(r.symbols, r.pitch)[1:]
                    read.update(kana=r.tokens, ids=ids, stress=stress)
                except NothingToRead:
                    read.update(kana="", ids=[], stress=[])
                except ValueError as error:  # a reading the reference cannot speak
                    read.update(error=str(error))
                    failed += 1
                row["read"].append(read)
            rows.append(row)
        (out / f"readings-{precision}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
        tensors = {}
        for i, (text, speaker, speed, shift, spread, seed) in enumerate(SPEECH):
            r = yomi.read(text)
            ids, stress = model_input(r.symbols, r.pitch)[1:]
            for name, value in utterance(torch, voice, ids, stress, speaker, speed, shift, spread, seed).items():
                tensors[f"case{i}.{name}"] = value
            kana, _, accent = logits(torch, yomi, yomi.prepare(text))
            tensors.update({f"text{i}.kana": kana, f"text{i}.accent": accent})
        metadata = {"texts": json.dumps([yomi.prepare(s[0]) for s in SPEECH], ensure_ascii=False)}
        save_file(tensors, out / f"speech-{precision}.safetensors", metadata)
        count = sum(len(r["read"]) for r in rows)
        print(f"{precision}: {len(rows)} texts, {count} sentences, {failed} the reference cannot read, {len(SPEECH)} spoken")


def speak(checkpoints, precision, texts, out):
    import soundfile
    from chibi_tts import infer

    out.mkdir(parents=True, exist_ok=True)
    voice, yomi = load(checkpoints, precision)
    for i, text in enumerate(texts.read_text(encoding="utf-8").splitlines()):
        for name in voice.config.voices:
            wave, _ = infer.speak(voice, yomi, text, name)
            soundfile.write(out / f"{i:03}-{name}.wav", wave.numpy(), 24000)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fixture").add_argument("out", type=Path)
    command = commands.add_parser("real")
    command.add_argument("checkpoints", type=Path)
    command.add_argument("out", type=Path)
    command.add_argument("texts", type=Path, nargs="*")
    command = commands.add_parser("speak")
    command.add_argument("checkpoints", type=Path)
    command.add_argument("precision", choices=("float", "int8", "int4"))
    command.add_argument("texts", type=Path)
    command.add_argument("out", type=Path)
    args = parser.parse_args()
    for folder in ("chibi-tts/src", "chibi-yomi/src", "chibi-runtime/reference/common/src"):
        sys.path.insert(0, str(args.code / folder))
    if args.command == "fixture":
        fixture(args.out)
    elif args.command == "real":
        real(args.checkpoints, args.out, args.texts)
    else:
        speak(args.checkpoints, args.precision, args.texts, args.out)


if __name__ == "__main__":
    main()
