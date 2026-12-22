#!/usr/bin/env python3
"""Generate diverse Russian positive + hard-negative + general-negative audio dataset for 'Домовой'."""
from __future__ import annotations

import argparse
import asyncio
import pathlib
import shutil
import subprocess

import numpy as np
import soundfile as sf
import torch

BASE = pathlib.Path(__file__).resolve().parent.parent
DATA = BASE / "data"
POS_RAW = DATA / "pos_raw"
NEG_HARD_RAW = DATA / "neg_hard_raw"
NEG_GEN_RAW = DATA / "neg_gen_raw"
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"

SR = 16000

# Positive text variations for stress/intonation/prosody diversity
POS_TEXTS = [
    "Домовой",
    "Домовой!",
    "Домовой?",
    "Домово+й",
    "Домовой.",
    "Домово+й!",
    "Домово+й?",
]

# Phonetic confusables & Russian words sharing syllables with 'Домовой'
HARD_NEG_TEXTS = [
    "домой", "домой!", "пора домой", "иду домой", "вернулся домой",
    "дом", "дома", "я дома", "умный дом", "дом два", "дом кино",
    "домашний", "домашняя", "домашние", "домашнего", "домашний сервер",
    "домофон", "открой домофон", "звонит домофон",
    "домохозяйка", "домоуправление", "домочадцы",
    "довольный", "довольно", "доволен", "я доволен", "довольно хорошо",
    "дорогой", "дорогая", "дорого", "дорогой друг",
    "давай", "давайте", "давай посмотрим", "давай включим", "подавай",
    "дымовой", "дымовая", "духовой", "дождевой", "дождевая",
    "годовой", "родовой", "ходовой", "судовой", "садовый", "медовый", "ледовый",
    "рядовой", "передовой", "трудовой", "фронтовой", "боевой", "мировой",
    "полевой", "нулевой", "ключевой", "мозговой", "круговой", "игровой", "биржевой",
    "деловой", "силовой", "ценовой", "тепловой", "звуковой", "световой", "часовой",
    "половой", "головной", "основной", "заводной", "выходной", "проходной", "входной",
    "договор", "доклад", "довод", "доход", "досмотр", "доступ", "досуг",
    "дождь", "дождик", "дочка", "доктор", "доллар", "долго", "должен",
    "думаю", "думал", "подумай", "придумай", "додумал",
    "другой", "другая", "дорогой мой", "добрый день", "доброе утро", "добрый вечер",
    "до свидания", "до встречи", "до завтра", "до утра", "до моста", "до конца",
    "подожди", "подождите", "подойди", "подошёл", "домой пора",
    "до морей", "до новой", "до моего", "том второй", "дом большой",
    "домовой книги", "домовая книга", "домовые счета",
]

# General Russian speech / TV / smart home phrases (anti-false-wake against TV & daily chatter)
GEN_NEG_TEXTS = [
    "выключи телевизор в гостиной",
    "включи первый канал пожалуйста",
    "сделай погромче немного",
    "сделай потише телевизор",
    "какая сегодня погода в москве",
    "когда ближайший матч чемпионата",
    "кто играет сегодня в финале турнира",
    "команда забила гол на последней минуте",
    "обе сборные сыграли сегодня вничью",
    "сегодня в программе новостей главные события дня",
    "рекламная пауза на первом канале",
    "смотрите сегодня вечером новый детективный сериал",
    "температура воздуха плюс пятнадцать градусов, ветер слабый",
    "выключи торшер и гирлянду на улице",
    "поставь таймер на десять минут",
    "сколько сейчас времени",
    "передай музыку на телевизор",
    "включи какую нибудь спокойную музыку",
    "найди мой телефон пожалуйста",
    "алиса привет как дела",
    "окей гугл включи свет",
    "добрый вечер уважаемые телезрители в эфире вести",
    "в первом тайме команды показали отличный футбол",
    "на кухне работает аэрогриль при ста восьмидесяти градусах",
    "не забудь купить молоко хлеб и яблоки",
    "проверка связи один два три четыре пять",
    "позвони мне когда будешь свободен",
    "какой интересный фильм идёт сейчас по телевизору",
    "советская киноклассика сегодня на канале мосфильм",
    "да конечно всё хорошо спасибо большое",
    "нет я не хочу сейчас ничего смотреть",
    "может быть завтра поедем за город",
    "отличный вечер сегодня выдался",
    "ты слышал что сказали в новостях",
    "подожди секунду я сейчас подойду",
    "где лежит пульт от телевизора",
    "в комнате стало немного прохладно включи камин",
    "робот пылесос закончил уборку в гостиной",
    "хорошо давай обсудим это завтра утром",
    "прямая трансляция матча начнётся в двадцать два часа",
]


def resample_to_16k(wav: np.ndarray, orig_sr: int) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if orig_sr == SR:
        return wav
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(orig_sr, SR)
    return resample_poly(wav, SR // g, orig_sr // g).astype(np.float32)


def trim_silence(wav: np.ndarray, thr: float = 0.015, pad: int = 800) -> np.ndarray:
    idx = np.where(np.abs(wav) > thr)[0]
    if len(idx) == 0:
        return wav
    s = max(0, int(idx[0]) - pad)
    e = min(len(wav), int(idx[-1]) + pad)
    return wav[s:e]


def gen_silero():
    print("[1/3] Loading Silero TTS v4 RU...")
    model, _ = torch.hub.load(
        repo_or_dir="snakers4/silero-models",
        model="silero_tts",
        language="ru",
        speaker="v4_ru",
        trust_repo=True,
    )
    model.to(torch.device("cpu"))
    speakers = ["aidar", "baya", "kseniya", "xenia", "eugene"]
    # Also generate 6 random speaker embeddings for extra vocal diversity
    rand_count = 0

    def synth_one(text: str, spk: str, out_path: pathlib.Path):
        if out_path.exists():
            return
        # Silero uses '+' for stress; keep it for Silero
        audio = model.apply_tts(text=text, speaker=spk, sample_rate=48000, put_accent=True, put_yo=True)
        wav = trim_silence(resample_to_16k(audio.numpy(), 48000))
        if len(wav) >= 2400:
            sf.write(out_path, wav, SR, subtype="PCM_16")

    # Positives: 5 fixed speakers x all variations + 25 random speaker draws!
    print("  Synthesizing Silero positives...")
    for spk in speakers:
        for idx, txt in enumerate(POS_TEXTS):
            synth_one(txt, spk, POS_RAW / f"silero_{spk}_v{idx}.wav")
    for r in range(160):
        txt = POS_TEXTS[r % len(POS_TEXTS)]
        out_p = POS_RAW / f"silero_rand_{r:03d}.wav"
        if not out_p.exists():
            try:
                audio = model.apply_tts(text=txt, speaker="random", sample_rate=48000, put_accent=True, put_yo=True)
                wav = trim_silence(resample_to_16k(audio.numpy(), 48000))
                if len(wav) >= 2400:
                    sf.write(out_p, wav, SR, subtype="PCM_16")
                    rand_count += 1
            except Exception as e:
                print(f"  silero random {r} err: {e}")

    # Hard negatives with random voices too (high diversity!)
    print("  Synthesizing Silero hard negatives (fixed + random voices)...")
    for spk in speakers:
        for idx, txt in enumerate(HARD_NEG_TEXTS):
            synth_one(txt, spk, NEG_HARD_RAW / f"silero_{spk}_h{idx:03d}.wav")
    for r in range(len(HARD_NEG_TEXTS)):
        out_p = NEG_HARD_RAW / f"silero_rand_h{r:03d}.wav"
        if not out_p.exists():
            try:
                audio = model.apply_tts(text=HARD_NEG_TEXTS[r], speaker="random", sample_rate=48000, put_accent=True, put_yo=True)
                wav = trim_silence(resample_to_16k(audio.numpy(), 48000))
                if len(wav) >= 2400:
                    sf.write(out_p, wav, SR, subtype="PCM_16")
            except Exception:
                pass

    # General negatives: all speakers + random voices
    print("  Synthesizing Silero general negatives...")
    for spk in speakers:
        for idx, txt in enumerate(GEN_NEG_TEXTS):
            synth_one(txt, spk, NEG_GEN_RAW / f"silero_{spk}_g{idx:03d}.wav")
    for r in range(len(GEN_NEG_TEXTS)):
        out_p = NEG_GEN_RAW / f"silero_rand_g{r:03d}.wav"
        if not out_p.exists():
            try:
                audio = model.apply_tts(text=GEN_NEG_TEXTS[r], speaker="random", sample_rate=48000, put_accent=True, put_yo=True)
                wav = trim_silence(resample_to_16k(audio.numpy(), 48000))
                if len(wav) >= 2400:
                    sf.write(out_p, wav, SR, subtype="PCM_16")
            except Exception:
                pass
    print(f"  Silero done (random positives added: {rand_count})")


async def gen_edge_tts():
    print("[2/3] Synthesizing Edge-TTS Russian Neural voices (Dmitry + Svetlana)...")
    import edge_tts

    voices = ["ru-RU-DmitryNeural", "ru-RU-SvetlanaNeural"]
    rates = ["-20%", "-10%", "+0%", "+10%", "+20%"]
    pitches = ["-8Hz", "-4Hz", "+0Hz", "+4Hz", "+8Hz"]
    sem = asyncio.Semaphore(6)

    async def synth(text: str, voice: str, rate: str, pitch: str, out_wav: pathlib.Path):
        if out_wav.exists():
            return
        clean_text = text.replace("+", "")
        tmp_mp3 = out_wav.with_suffix(".mp3")
        async with sem:
            try:
                comm = edge_tts.Communicate(clean_text, voice=voice, rate=rate, pitch=pitch)
                await comm.save(str(tmp_mp3))
                subprocess.run(
                    [FFMPEG, "-y", "-loglevel", "error", "-i", str(tmp_mp3), "-ar", "16000", "-ac", "1", str(out_wav)],
                    check=True,
                )
                wav, sr = sf.read(out_wav, dtype="float32")
                wav = trim_silence(wav)
                if len(wav) >= 2400:
                    sf.write(out_wav, wav, SR, subtype="PCM_16")
            except Exception as e:
                print(f"  edge_tts err ({out_wav.name}): {e}")
            finally:
                if tmp_mp3.exists():
                    tmp_mp3.unlink()

    tasks = []
    # Positives: rich rate x pitch grid for both Dmitry and Svetlana (50+ clips per voice!)
    for v_idx, voice in enumerate(voices):
        vtag = "dmitry" if "Dmitry" in voice else "svetlana"
        for r_idx, rate in enumerate(rates):
            for p_idx, pitch in enumerate(pitches):
                txt = ["Домовой", "Домовой!", "Домовой?"][(r_idx + p_idx) % 3]
                tasks.append(synth(txt, voice, rate, pitch, POS_RAW / f"edge_{vtag}_r{r_idx}_p{p_idx}.wav"))

        # Hard negatives (with neutral + slightly fast/slow rates)
        for h_idx, txt in enumerate(HARD_NEG_TEXTS):
            rate = rates[h_idx % 3 + 1]
            tasks.append(synth(txt, voice, rate, "+0Hz", NEG_HARD_RAW / f"edge_{vtag}_h{h_idx:03d}.wav"))

        # General negatives
        for g_idx, txt in enumerate(GEN_NEG_TEXTS):
            rate = rates[g_idx % 3 + 1]
            tasks.append(synth(txt, voice, rate, "+0Hz", NEG_GEN_RAW / f"edge_{vtag}_g{g_idx:03d}.wav"))

    await asyncio.gather(*tasks)
    print("  Edge-TTS done.")


def gen_macos_say():
    if shutil.which("say") is None:
        print("[3/3] Skipping macOS 'say' synthesis (command not available on this OS).")
        return
    print("[3/3] Synthesizing macOS Russian voices (say)...")
    res = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True)
    ru_voices = []
    for line in res.stdout.splitlines():
        if "ru_RU" in line:
            vname = line.split("(")[0].strip()
            if vname and vname not in ru_voices:
                ru_voices.append(vname)
    print("  Found macOS RU voices:", ru_voices)
    for v in ru_voices:
        vtag = v.lower().replace(" ", "_")
        for r_idx, rate in enumerate([150, 175, 200, 225]):
            out_wav = POS_RAW / f"say_{vtag}_r{r_idx}.wav"
            if out_wav.exists():
                continue
            tmp_aiff = out_wav.with_suffix(".aiff")
            try:
                subprocess.run(["say", "-v", v, "-r", str(rate), "-o", str(tmp_aiff), "Домовой"], check=True)
                subprocess.run(
                    [FFMPEG, "-y", "-loglevel", "error", "-i", str(tmp_aiff), "-ar", "16000", "-ac", "1", str(out_wav)],
                    check=True,
                )
                wav, _ = sf.read(out_wav, dtype="float32")
                wav = trim_silence(wav)
                if len(wav) >= 2400:
                    sf.write(out_wav, wav, SR, subtype="PCM_16")
            except Exception as e:
                print(f"  say {v} err: {e}")
            finally:
                if tmp_aiff.exists():
                    tmp_aiff.unlink()

        for h_idx, txt in enumerate(HARD_NEG_TEXTS[:40]):
            out_wav = NEG_HARD_RAW / f"say_{vtag}_h{h_idx:03d}.wav"
            if out_wav.exists():
                continue
            tmp_aiff = out_wav.with_suffix(".aiff")
            try:
                subprocess.run(["say", "-v", v, "-o", str(tmp_aiff), txt], check=True)
                subprocess.run(
                    [FFMPEG, "-y", "-loglevel", "error", "-i", str(tmp_aiff), "-ar", "16000", "-ac", "1", str(out_wav)],
                    check=True,
                )
                wav, _ = sf.read(out_wav, dtype="float32")
                wav = trim_silence(wav)
                if len(wav) >= 2400:
                    sf.write(out_wav, wav, SR, subtype="PCM_16")
            except Exception:
                pass
            finally:
                if tmp_aiff.exists():
                    tmp_aiff.unlink()


def main():
    global BASE, DATA, POS_RAW, NEG_HARD_RAW, NEG_GEN_RAW
    parser = argparse.ArgumentParser(description="Generate Russian wake-word dataset for 'Домовой'.")
    parser.add_argument(
        "--work-dir",
        type=pathlib.Path,
        default=BASE,
        help="Workspace directory containing data/ (default: repo root)",
    )
    parser.add_argument(
        "--with-edge-tts",
        action="store_true",
        help="Also synthesize voices via edge-tts (requires internet & edge-tts package)",
    )
    parser.add_argument(
        "--skip-macos-say",
        action="store_true",
        help="Skip macOS built-in 'say' synthesis",
    )
    args = parser.parse_args()

    BASE = args.work_dir.resolve()
    DATA = BASE / "data"
    POS_RAW = DATA / "pos_raw"
    NEG_HARD_RAW = DATA / "neg_hard_raw"
    NEG_GEN_RAW = DATA / "neg_gen_raw"
    for d in (POS_RAW, NEG_HARD_RAW, NEG_GEN_RAW):
        d.mkdir(parents=True, exist_ok=True)

    gen_silero()
    if args.with_edge_tts:
        asyncio.run(gen_edge_tts())
    if not args.skip_macos_say:
        gen_macos_say()
    print(
        f"\n[SUMMARY] pos_raw={len(list(POS_RAW.glob('*.wav')))} | "
        f"neg_hard_raw={len(list(NEG_HARD_RAW.glob('*.wav')))} | "
        f"neg_gen_raw={len(list(NEG_GEN_RAW.glob('*.wav')))}"
    )


if __name__ == "__main__":
    main()
