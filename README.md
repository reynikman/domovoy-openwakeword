# domovoy-openwakeword

Русскоязычная модель ключевого слова **«Домовой»** (`domovoy.onnx`) и воспроизводимый пайплайн её обучения для **[openWakeWord](https://github.com/dscripka/openWakeWord)** (совместимо с [Home Assistant / Wyoming openWakeWord](https://github.com/rhasspy/wyoming-openwakeword), [Pulsar](https://github.com/Morvex885/pulsar) на Rust `tract` и `onnxruntime`).

Russian wake-word model **«Домовой»** (*Domovoy*) and reproducible training pipeline for **openWakeWord**, compatible with Home Assistant / Wyoming openWakeWord, `onnxruntime`, and Rust `tract` (tested on armv7 Yandex Station Mini 2 running Pulsar).

---

## Готовая модель / Pretrained Model

| Параметр / Property | Значение / Value |
|---|---|
| Файл / File | [`models/domovoy.onnx`](models/domovoy.onnx) |
| Размер / Size | 802 KiB (821,141 bytes) |
| SHA-256 | `452118488645ee7ba1023ef0b08a6f0beca5aa288bbe6c49d6feb653bfcc9ebe` |
| ONNX opset | 13 |
| Операторы / Ops | `Reshape`, `Gemm`, `Relu`, `Sigmoid` (BatchNorm folded — без нестандартных ops, работает в `tract` и `onnxruntime`) |
| Вход / Input | `input`: `float32[1, 16, 96]` (16 окон по 96-мерному эмбеддингу openWakeWord, шаг 80 мс) |
| Выход / Output | `output`: `float32[1, 1]` (вероятность `[0.0, 1.0]`) |
| Порог / Threshold | Рекомендуемый старт: `0.50`–`0.65` (с cooldown ~1.5 с / 19 кадров) |

---

## Быстрый старт / Quick Start

### 1. Home Assistant (Wyoming openWakeWord)

1. Скопируйте `models/domovoy.onnx` в каталог пользовательских моделей дополнения `openWakeWord` (обычно `/share/openwakeword/domovoy.onnx`).
2. Перезапустите дополнение `openWakeWord`.
3. В настройках голосового ассистента (**Настройки → Голосовые ассистенты → Assist**) выберите wake word `domovoy`.

### 2. Pulsar (Яндекс Станции, ветка openWakeWord)

1. Скачайте базовые экстракторы признаков openWakeWord (`melspectrogram.onnx` и `embedding_model.onnx`) из [релизов openWakeWord](https://github.com/dscripka/openWakeWord/releases) (лицензия Apache-2.0).
2. Поместите `melspectrogram.onnx`, `embedding_model.onnx` и `domovoy.onnx` в каталог моделей openWakeWord на станции.
3. Задайте порог срабатывания `0.50`–`0.62` (выше — меньше ложных срабатываний от телевизора, ниже — выше чувствительность на расстоянии).

### 3. Проверка модели на Python / Quick Python Sanity Check

```python
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("models/domovoy.onnx", providers=["CPUExecutionProvider"])
dummy = np.zeros((1, 16, 96), dtype=np.float32)
prob = float(sess.run(None, {"input": dummy})[0].reshape(-1)[0])
print(f"Silence score: {prob:.6f}")
```

---

## Как переобучить под себя или другое русское слово / Retraining

Пайплайн состоит из двух скриптов в `scripts/`:

1. **`scripts/generate_dataset.py`** — синтезирует:
   - позитивные примеры («Домовой» с разными ударениями/интонациями) через **Silero TTS v4 RU** (5 фиксированных дикторов + 160 случайных голосов), опционально **Edge-TTS** (`--with-edge-tts`) и системные голоса macOS (`say`, пропускаются автоматически на Linux/Windows);
   - ~120 фонетически близких «жёстких негативов» (*домой, домашний, домофон, довольный, дорогой, давай, дымовой, годовой…*);
   - 40 бытовых/телевизионных русских фраз против ложных срабатываний на речь и ТВ.
2. **`scripts/train_domovoy_v2.py`** — извлекает потоковые эмбеддинги openWakeWord (шаг 80 мс, 16 кГц PCM16), применяет аугментацию (синтетическая реверберация RT60 0.15–0.55 с, скорость 0.88–1.14×, полосовой фильтр, розовый шум и фоновая речь), и обучает классификатор `DomovoyNet` (`1536 → 128 → 64 → 1`) в два этапа с **Hard Negative Mining** по реальным фоновым эмбеддингам (~11 ч), затем сворачивает BatchNorm и экспортирует чистый ONNX (opset 13).

### Шаги воспроизведения

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

1. Скачайте базовые модели openWakeWord в `models/`:
   - `models/melspectrogram.onnx`
   - `models/embedding_model.onnx`
   из [dscripka/openWakeWord/releases](https://github.com/dscripka/openWakeWord/releases).
2. Скачайте предвычисленные реальные негативные эмбеддинги `validation_set_features.npy` (~11 ч реального аудио) из [davidscripka/openwakeword_features](https://huggingface.co/datasets/davidscripka/openwakeword_features) и сохраните как `data/oww_real_neg_11h.npy` (либо передайте путь через `--real-neg`).
3. *(Опционально)* Положите 10–30 записей вашего голоса (16 кГц, mono WAV) в `data/pos_live/` — скрипт автоматически подмешает их в обучающую выборку.
4. Сгенерируйте синтетический датасет и запустите обучение:

```bash
python3 scripts/generate_dataset.py
python3 scripts/train_domovoy_v2.py --output models/domovoy.onnx
```

Чтобы обучить **другое русское слово**, достаточно заменить `POS_TEXTS` и `HARD_NEG_TEXTS` в `scripts/generate_dataset.py` (и `EXCLUDED_HARD_IDS` в `scripts/train_domovoy_v2.py`, если какие-то фразы содержат само ключевое слово).

---

## Лицензия и сторонние компоненты / License & Attribution

- Код скриптов и обученная модель `models/domovoy.onnx` распространяются под лицензией **MIT** (см. [`LICENSE`](LICENSE)).
- Архитектура экстракции признаков и базовые модели `melspectrogram.onnx` / `embedding_model.onnx` принадлежат проекту [openWakeWord](https://github.com/dscripka/openWakeWord) (Apache-2.0) и не включены в этот репозиторий.
- Синтез русской речи при генерации датасета использует [Silero Models](https://github.com/snakers4/silero-models) (MIT).
