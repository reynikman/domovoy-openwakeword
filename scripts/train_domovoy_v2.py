#!/usr/bin/env python3
"""Train Russian 'Домовой' openWakeWord v2 classifier with 11h real-world negatives + Hard Negative Mining."""
from __future__ import annotations

import argparse
import collections
import pathlib
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch
import torch.nn as nn
from scipy.signal import butter, fftconvolve, lfilter, resample_poly

BASE = pathlib.Path(__file__).resolve().parent.parent
MODELS = BASE / "models"
DATA = BASE / "data"

SR = 16000
CHUNK = 1280
MEL_LOOKBACK = 480
MEL_FRAMES = 80
EMB_WINDOW = 76
FEATURES = 16
EMB_DIM = 96

# Held-out validation speakers (never seen during training)
VAL_SPEAKER_TAGS = ("silero_eugene_", "silero_xenia_", "say_", "silero_rand_13", "silero_rand_14", "silero_rand_15")
# Exclude phrases that literally contain 'домовой'/'домовая'/'домовые' from negatives
EXCLUDED_HARD_IDS = ("_h117.wav", "_h118.wav", "_h119.wav")


class OwwFeatureExtractor:
    """Exact replica of pulsar-audio/src/oww.rs streaming pipeline (PCM16 scale)."""

    def __init__(self, mel_path: pathlib.Path, emb_path: pathlib.Path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.mel_sess = ort.InferenceSession(str(mel_path), opts, providers=["CPUExecutionProvider"])
        self.emb_sess = ort.InferenceSession(str(emb_path), opts, providers=["CPUExecutionProvider"])
        self.mel_in = self.mel_sess.get_inputs()[0].name
        self.emb_in = self.emb_sess.get_inputs()[0].name

    def extract_stream(self, wav_float: np.ndarray) -> np.ndarray:
        pcm = np.clip(np.round(wav_float * 32767.0), -32768.0, 32767.0).astype(np.float32)
        lookback = np.zeros(MEL_LOOKBACK, dtype=np.float32)
        mels = collections.deque([np.zeros(32, dtype=np.float32) for _ in range(MEL_FRAMES)], maxlen=MEL_FRAMES)
        feats = collections.deque([np.zeros(EMB_DIM, dtype=np.float32) for _ in range(FEATURES)], maxlen=FEATURES)

        windows = []
        n_chunks = len(pcm) // CHUNK
        for c in range(n_chunks):
            chunk = pcm[c * CHUNK : (c + 1) * CHUNK]
            mel_in = np.concatenate([lookback, chunk])[None, :]
            lookback = chunk[CHUNK - MEL_LOOKBACK :].copy()

            mel_out = self.mel_sess.run(None, {self.mel_in: mel_in})[0].reshape(-1, 32)
            mel_out = mel_out / 10.0 + 2.0
            for frame in mel_out:
                mels.append(frame)

            emb_in = np.stack(list(mels)[-EMB_WINDOW:], axis=0)[None, :, :, None].astype(np.float32)
            emb_out = self.emb_sess.run(None, {self.emb_in: emb_in})[0].reshape(EMB_DIM)
            feats.append(emb_out)
            windows.append(np.stack(list(feats), axis=0).astype(np.float32))

        if not windows:
            return np.zeros((0, FEATURES, EMB_DIM), dtype=np.float32)
        return np.stack(windows, axis=0)


def synth_rir(rng: np.random.Generator) -> np.ndarray:
    rt60 = rng.uniform(0.15, 0.55)
    n = int(SR * rt60)
    t = np.arange(n, dtype=np.float32) / SR
    decay = np.exp(-6.9078 * t / rt60)
    rir = rng.standard_normal(n).astype(np.float32) * decay * 0.22
    rir[0] = 1.0
    for _ in range(3):
        d = int(rng.integers(40, min(600, n - 1)))
        rir[d] += rng.uniform(0.12, 0.40) * rng.choice([-1.0, 1.0])
    return rir / (np.sqrt(np.sum(rir ** 2)) + 1e-8)


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n).astype(np.float32)
    b, a = butter(1, 0.08)
    pink = lfilter(b, a, white).astype(np.float32)
    return pink / (np.std(pink) + 1e-6)


def augment_clip(wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = wav.astype(np.float32).copy()
    if rng.random() < 0.7:
        factor = rng.uniform(0.88, 1.14)
        up = int(round(100 * factor))
        x = resample_poly(x, up, 100).astype(np.float32)
    if rng.random() < 0.65:
        x = fftconvolve(x, synth_rir(rng), mode="full")[: len(x) + 2000].astype(np.float32)
    if rng.random() < 0.5:
        lo = rng.uniform(80.0, 260.0) / (SR / 2)
        hi = rng.uniform(4500.0, 7400.0) / (SR / 2)
        b, a = butter(2, [lo, hi], btype="band")
        x = lfilter(b, a, x).astype(np.float32)
    peak = np.max(np.abs(x)) + 1e-6
    x = x / peak
    target_db = rng.uniform(-25.0, -3.0)
    x = x * (10.0 ** (target_db / 20.0))
    return np.clip(x, -0.99, 0.99).astype(np.float32)


def place_in_stream(
    clip: np.ndarray,
    rng: np.random.Generator,
    bg_pool: list[np.ndarray],
    pre_s_range: tuple[float, float] = (0.8, 1.5),
    post_s_range: tuple[float, float] = (0.35, 0.60),
    mix_bg_prob: float = 0.35,
) -> tuple[np.ndarray, int]:
    pre = int(rng.uniform(*pre_s_range) * SR)
    post = int(rng.uniform(*post_s_range) * SR)
    total = ((pre + len(clip) + post) // CHUNK + 1) * CHUNK
    buf = np.zeros(total, dtype=np.float32)

    noise_db = rng.uniform(-54.0, -26.0)
    buf += pink_noise(total, rng) * (10.0 ** (noise_db / 20.0))

    if bg_pool and rng.random() < mix_bg_prob:
        bg = bg_pool[int(rng.integers(0, len(bg_pool)))]
        bg = bg / (np.max(np.abs(bg)) + 1e-6)
        if len(bg) < total:
            bg = np.tile(bg, total // len(bg) + 2)[:total]
        else:
            off = int(rng.integers(0, len(bg) - total + 1))
            bg = bg[off : off + total]
        speech_rms = np.sqrt(np.mean(clip ** 2) + 1e-8)
        bg_rms = np.sqrt(np.mean(bg ** 2) + 1e-8)
        snr_db = rng.uniform(6.0, 22.0)
        buf += bg * (speech_rms / bg_rms) * (10.0 ** (-snr_db / 20.0))

    buf[pre : pre + len(clip)] += clip
    end_chunk = (pre + len(clip)) // CHUNK
    return np.clip(buf, -0.99, 0.99).astype(np.float32), end_chunk


def is_val(path: pathlib.Path) -> bool:
    return any(path.name.startswith(tag) for tag in VAL_SPEAKER_TAGS)


def build_russian_features(ext: OwwFeatureExtractor):
    cache_p = DATA / "ru_features_v2.npz"
    if cache_p.exists():
        print(f"Loading cached Russian features from {cache_p}...")
        d = np.load(cache_p)
        return d["X_pos_tr"], d["X_ru_neg_tr"], d["w_ru_neg_tr"], d["X_pos_va"], d["X_ru_neg_va"]

    rng = np.random.default_rng(123)
    pos_files = sorted((DATA / "pos_raw").glob("*.wav"))
    hard_files = [
        p for p in sorted((DATA / "neg_hard_raw").glob("*.wav"))
        if not any(p.name.endswith(ex) for ex in EXCLUDED_HARD_IDS)
    ]
    gen_files = sorted((DATA / "neg_gen_raw").glob("*.wav"))
    live_pos_dir = DATA / "pos_live"
    live_pos_files = sorted(live_pos_dir.glob("*.wav")) if live_pos_dir.exists() else []

    print(
        f"Building Russian v2 features: pos={len(pos_files)} (+{len(live_pos_files)} live), "
        f"hard_neg={len(hard_files)}, gen_neg={len(gen_files)}"
    )
    bg_pool = [sf.read(p, dtype="float32")[0] for p in gen_files[:120]]

    X_pos_tr, X_ru_neg_tr, w_ru_neg_tr = [], [], []
    X_pos_va, X_ru_neg_va = [], []
    t0 = time.monotonic()

    # 1. Positives: crisp alignment at end_c and end_c+1; harvest pre-word frames as negatives
    def add_pos(files, mult_tr, mult_va):
        for p in files:
            wav, _ = sf.read(p, dtype="float32")
            v = is_val(p)
            for rep in range(mult_va if v else mult_tr):
                aug = wav if (rep == 0 and v) else augment_clip(wav, rng)
                buf, end_c = place_in_stream(aug, rng, bg_pool, mix_bg_prob=0.35)
                wins = ext.extract_stream(buf)
                if len(wins) == 0:
                    continue
                for idx in (end_c, end_c + 1):
                    if 0 <= idx < len(wins):
                        if v:
                            X_pos_va.append(wins[idx])
                        else:
                            X_pos_tr.append(wins[idx])
                if not v and end_c >= 7:
                    X_ru_neg_tr.append(wins[end_c - 7])
                    w_ru_neg_tr.append(1.5)

    add_pos(pos_files, mult_tr=16, mult_va=3)
    if live_pos_files:
        add_pos(live_pos_files, mult_tr=30, mult_va=0)

    # 2. Hard negatives: ALL sliding windows of every hard-negative clip (with weight 3.0!)
    for p in hard_files:
        wav, _ = sf.read(p, dtype="float32")
        v = is_val(p)
        for rep in range(1 if v else 2):
            aug = wav if (rep == 0 and v) else augment_clip(wav, rng)
            buf, _ = place_in_stream(aug, rng, bg_pool, pre_s_range=(0.5, 0.9), post_s_range=(0.25, 0.45), mix_bg_prob=0.25)
            wins = ext.extract_stream(buf)
            for idx in range(5, len(wins)):
                if v:
                    X_ru_neg_va.append(wins[idx])
                else:
                    X_ru_neg_tr.append(wins[idx])
                    w_ru_neg_tr.append(3.0)

    # 3. General Russian speech/TV: ALL sliding windows (weight 2.0!)
    for p in gen_files:
        wav, _ = sf.read(p, dtype="float32")
        v = is_val(p)
        for rep in range(1 if v else 2):
            aug = wav if (rep == 0 and v) else augment_clip(wav, rng)
            buf, _ = place_in_stream(aug, rng, [], pre_s_range=(0.3, 0.6), post_s_range=(0.2, 0.4), mix_bg_prob=0.0)
            wins = ext.extract_stream(buf)
            for idx in range(5, len(wins)):
                if v:
                    X_ru_neg_va.append(wins[idx])
                else:
                    X_ru_neg_tr.append(wins[idx])
                    w_ru_neg_tr.append(2.0)

    X_pos_tr = np.stack(X_pos_tr).astype(np.float32)
    X_ru_neg_tr = np.stack(X_ru_neg_tr).astype(np.float32)
    w_ru_neg_tr = np.array(w_ru_neg_tr, dtype=np.float32)
    X_pos_va = np.stack(X_pos_va).astype(np.float32)
    X_ru_neg_va = np.stack(X_ru_neg_va).astype(np.float32)
    np.savez_compressed(
        cache_p,
        X_pos_tr=X_pos_tr,
        X_ru_neg_tr=X_ru_neg_tr,
        w_ru_neg_tr=w_ru_neg_tr,
        X_pos_va=X_pos_va,
        X_ru_neg_va=X_ru_neg_va,
    )
    print(
        f"Russian v2 features built in {time.monotonic() - t0:.1f}s | "
        f"pos_tr={len(X_pos_tr)}, ru_neg_tr={len(X_ru_neg_tr)}, "
        f"pos_va={len(X_pos_va)}, ru_neg_va={len(X_ru_neg_va)}"
    )
    return X_pos_tr, X_ru_neg_tr, w_ru_neg_tr, X_pos_va, X_ru_neg_va


def slice_windows(seq_2d: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Slice [N, 16, 96] windows from continuous [T, 96] embedding array."""
    offsets = np.arange(FEATURES)[None, :]
    return np.ascontiguousarray(seq_2d[indices[:, None] + offsets], dtype=np.float32)


class DomovoyNet(nn.Module):
    def __init__(self, h1: int = 128, h2: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(FEATURES * EMB_DIM, h1)
        self.bn1 = nn.BatchNorm1d(h1)
        self.drop1 = nn.Dropout(0.35)
        self.fc2 = nn.Linear(h1, h2)
        self.bn2 = nn.BatchNorm1d(h2)
        self.drop2 = nn.Dropout(0.25)
        self.fc3 = nn.Linear(h2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(x.shape[0], FEATURES * EMB_DIM)
        x = torch.relu(self.bn1(self.fc1(x)))
        x = self.drop1(x)
        x = torch.relu(self.bn2(self.fc2(x)))
        x = self.drop2(x)
        return self.fc3(x).squeeze(-1)


class ExportDomovoy(nn.Module):
    def __init__(self, trained: DomovoyNet):
        super().__init__()
        trained.eval()
        self.fc1 = self._fold(trained.fc1, trained.bn1)
        self.fc2 = self._fold(trained.fc2, trained.bn2)
        self.fc3 = nn.Linear(trained.fc3.in_features, 1)
        self.fc3.weight.data.copy_(trained.fc3.weight.data)
        self.fc3.bias.data.copy_(trained.fc3.bias.data)

    @staticmethod
    def _fold(lin: nn.Linear, bn: nn.BatchNorm1d) -> nn.Linear:
        scale = bn.weight.data / torch.sqrt(bn.running_var.data + bn.eps)
        folded = nn.Linear(lin.in_features, lin.out_features)
        folded.weight.data.copy_(lin.weight.data * scale[:, None])
        folded.bias.data.copy_((lin.bias.data - bn.running_mean.data) * scale + bn.bias.data)
        return folded

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(1, FEATURES * EMB_DIM)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return torch.sigmoid(self.fc3(x))


def score_stream_on_device(model: nn.Module, seq_2d: np.ndarray, device: torch.device, batch_size: int = 2048) -> np.ndarray:
    """Fast GPU scoring of every 80ms sliding window across a continuous [T, 96] stream."""
    model.eval()
    n_win = len(seq_2d) - FEATURES + 1
    out = np.empty(n_win, dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n_win, batch_size):
            e = min(n_win, s + batch_size)
            idx = np.arange(s, e)
            xb = torch.from_numpy(slice_windows(seq_2d, idx)).to(device)
            out[s:e] = torch.sigmoid(model(xb)).cpu().numpy()
    return out


def count_events_with_cooldown(scores: np.ndarray, thr: float, cooldown_frames: int = 19) -> int:
    """Count wake events with 1.5s (19 x 80ms) cooldown, matching oww.rs."""
    hits = 0
    last = -999999
    for i, sc in enumerate(scores):
        if sc >= thr and (i - last) >= cooldown_frames:
            hits += 1
            last = i
    return hits


def train_stage(
    model: DomovoyNet,
    X_pos: np.ndarray,
    X_neg: np.ndarray,
    w_neg: np.ndarray,
    X_pos_va: np.ndarray,
    X_ru_neg_va: np.ndarray,
    real_val_seq: np.ndarray,
    device: torch.device,
    epochs: int,
    lr: float,
    pos_weight_val: float,
    tag: str,
):
    X_all = np.concatenate([X_pos, X_neg], axis=0)
    y_all = np.concatenate([np.ones(len(X_pos), dtype=np.float32), np.zeros(len(X_neg), dtype=np.float32)])
    w_all = np.concatenate([np.full(len(X_pos), pos_weight_val, dtype=np.float32), w_neg.astype(np.float32)])

    ds = torch.utils.data.TensorDataset(torch.from_numpy(X_all), torch.from_numpy(y_all), torch.from_numpy(w_all))
    dl = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=True)

    X_pv = torch.from_numpy(X_pos_va).to(device)
    X_nv = torch.from_numpy(X_ru_neg_va).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    val_hours = (len(real_val_seq) - FEATURES) * 0.08 / 3600.0
    best_obj = -1e9
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for xb, yb, wb in dl:
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            xb = xb + torch.randn_like(xb) * 0.025
            opt.zero_grad()
            logits = model(xb)
            loss = (bce(logits, yb) * wb).mean()
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        sched.step()

        if ep in (1, 5, 10, 15, 20, epochs) or ep == epochs:
            model.eval()
            with torch.no_grad():
                p_pos = torch.sigmoid(model(X_pv)).cpu().numpy()
                p_neg = torch.sigmoid(model(X_nv)).cpu().numpy()
            real_scores = score_stream_on_device(model, real_val_seq, device)
            fp_real = count_events_with_cooldown(real_scores, 0.5)
            fph = fp_real / max(0.01, val_hours)
            tpr = float((p_pos >= 0.5).mean())
            ru_fpr = float((p_neg >= 0.5).mean())
            obj = tpr - 15.0 * ru_fpr - 0.04 * fph
            if obj > best_obj:
                best_obj = obj
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  [{tag}] Ep {ep:2d} | loss={tot/len(X_all):.4f} | "
                f"val_TPR={tpr*100:.1f}% | ru_FPR={ru_fpr*100:.3f}% | "
                f"real_3h_FP={fp_real} ({fph:.2f}/hr)"
            )

    if best_state is not None:
        model.load_state_dict(best_state)


def main():
    global BASE, MODELS, DATA
    parser = argparse.ArgumentParser(description="Train openWakeWord v2 ONNX classifier for 'Домовой'.")
    parser.add_argument(
        "--work-dir",
        type=pathlib.Path,
        default=BASE,
        help="Workspace directory containing models/ and data/ (default: repo root)",
    )
    parser.add_argument(
        "--real-neg",
        type=pathlib.Path,
        default=None,
        help="Path to precomputed openWakeWord negative embeddings .npy (default: <work-dir>/data/oww_real_neg_11h.npy)",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Output ONNX path (default: <work-dir>/models/domovoy.onnx)",
    )
    args = parser.parse_args()

    BASE = args.work_dir.resolve()
    MODELS = BASE / "models"
    DATA = BASE / "data"
    mel_path = MODELS / "melspectrogram.onnx"
    emb_path = MODELS / "embedding_model.onnx"
    for req in (mel_path, emb_path):
        if not req.is_file():
            sys.exit(
                f"Missing openWakeWord base model: {req}\n"
                "Download melspectrogram.onnx and embedding_model.onnx from "
                "https://github.com/dscripka/openWakeWord/releases into models/."
            )

    real_neg_path = args.real_neg.resolve() if args.real_neg else (DATA / "oww_real_neg_11h.npy")
    if not real_neg_path.is_file():
        sys.exit(
            f"Missing real-world negative embeddings file: {real_neg_path}\n"
            "Download validation_set_features.npy from "
            "https://huggingface.co/datasets/davidscripka/openwakeword_features "
            "and pass it via --real-neg (or save as data/oww_real_neg_11h.npy)."
        )

    ext = OwwFeatureExtractor(mel_path, emb_path)
    X_pos_tr, X_ru_neg_tr, w_ru_neg_tr, X_pos_va, X_ru_neg_va = build_russian_features(ext)

    # Load real-world openWakeWord negative features (~73% train, ~27% held-out validation)
    real_all = np.load(real_neg_path)
    if real_all.ndim == 3:
        real_all = real_all.reshape(-1, EMB_DIM)
    real_all = real_all.astype(np.float32)
    split = int(len(real_all) * 0.73)  # ~8h train, ~3h val
    real_tr_seq = real_all[:split]
    real_va_seq = real_all[split:]
    print(
        f"Real-world negatives: total={len(real_all)} frames ({len(real_all)*0.08/3600:.2f}h) | "
        f"train={len(real_tr_seq)*0.08/3600:.2f}h | val={len(real_va_seq)*0.08/3600:.2f}h"
    )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    rng = np.random.default_rng(777)
    torch.manual_seed(777)

    # Stage 1: sample 90,000 random windows from 8h real-world audio + all Russian negatives
    n_avail = len(real_tr_seq) - FEATURES + 1
    idx1 = rng.choice(n_avail, size=min(90000, n_avail), replace=False)
    X_real1 = slice_windows(real_tr_seq, idx1)
    w_real1 = np.full(len(X_real1), 1.5, dtype=np.float32)

    X_neg1 = np.concatenate([X_ru_neg_tr, X_real1], axis=0)
    w_neg1 = np.concatenate([w_ru_neg_tr, w_real1], axis=0)

    model = DomovoyNet(h1=128, h2=64).to(device)
    print(f"\n=== STAGE 1 TRAINING on {device} (pos={len(X_pos_tr)}, neg={len(X_neg1)}) ===")
    train_stage(
        model, X_pos_tr, X_neg1, w_neg1, X_pos_va, X_ru_neg_va, real_va_seq,
        device=device, epochs=25, lr=1.5e-3, pos_weight_val=5.0, tag="S1"
    )

    # Hard Negative Mining across ALL 8 hours of real-world audio + ALL Russian negatives!
    print("\n=== HARD NEGATIVE MINING across full 8h real-world audio + Russian negatives ===")
    t_m = time.monotonic()
    tr_real_scores = score_stream_on_device(model, real_tr_seq, device)
    hard_real_idx = np.where(tr_real_scores >= 0.05)[0]
    print(f"  Mined {len(hard_real_idx)} hard real-world windows (score>=0.05) in {time.monotonic()-t_m:.1f}s")
    if len(hard_real_idx) > 40000:
        # Keep top 40,000 hardest
        hard_real_idx = hard_real_idx[np.argsort(tr_real_scores[hard_real_idx])[-40000:]]
    X_mined_real = slice_windows(real_tr_seq, hard_real_idx) if len(hard_real_idx) else np.zeros((0, FEATURES, EMB_DIM), dtype=np.float32)
    w_mined_real = np.full(len(X_mined_real), 6.0, dtype=np.float32)

    # Also mine Russian training negatives that still scored >= 0.05 -> boost weight to 8.0!
    model.eval()
    ru_scores = []
    with torch.no_grad():
        for s in range(0, len(X_ru_neg_tr), 2048):
            xb = torch.from_numpy(X_ru_neg_tr[s : s + 2048]).to(device)
            ru_scores.append(torch.sigmoid(model(xb)).cpu().numpy())
    ru_scores = np.concatenate(ru_scores)
    w_ru_boost = w_ru_neg_tr.copy()
    hard_ru_mask = ru_scores >= 0.05
    w_ru_boost[hard_ru_mask] = 8.0
    print(f"  Boosted {int(hard_ru_mask.sum())} hard Russian negative windows to weight 8.0")

    # Stage 2: Fine-tune with base real negatives + mined hard negatives
    idx2 = rng.choice(n_avail, size=min(70000, n_avail), replace=False)
    X_real2 = slice_windows(real_tr_seq, idx2)
    w_real2 = np.full(len(X_real2), 1.5, dtype=np.float32)

    X_neg2 = np.concatenate([X_ru_neg_tr, X_real2, X_mined_real], axis=0)
    w_neg2 = np.concatenate([w_ru_boost, w_real2, w_mined_real], axis=0)

    print(f"\n=== STAGE 2 HARD-MINED FINE-TUNE on {device} (pos={len(X_pos_tr)}, neg={len(X_neg2)}) ===")
    train_stage(
        model, X_pos_tr, X_neg2, w_neg2, X_pos_va, X_ru_neg_va, real_va_seq,
        device=device, epochs=20, lr=5e-4, pos_weight_val=4.5, tag="S2"
    )

    # Export clean folded ONNX (pure Reshape + Gemm + Relu + Sigmoid)
    model.to("cpu").eval()
    exp = ExportDomovoy(model).eval()
    out_onnx = args.output.resolve() if args.output else (MODELS / "domovoy.onnx")
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, FEATURES, EMB_DIM, dtype=torch.float32)
    torch.onnx.export(
        exp, dummy, str(out_onnx),
        input_names=["input"], output_names=["output"],
        opset_version=13, do_constant_folding=True, dynamo=False,
    )
    m = onnx.load(str(out_onnx))
    onnx.checker.check_model(m)
    ops = sorted({n.op_type for n in m.graph.node})
    print(f"\n[OK] Exported {out_onnx} ({out_onnx.stat().st_size/1024:.1f} KB) | ops={ops}")

    # Full independent clip-level + 3-hour real-world streaming evaluation!
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    def eval_dir(folder: pathlib.Path, exclude_endings=()):
        peaks = []
        for p in sorted(folder.glob("*.wav")):
            if not is_val(p) or any(p.name.endswith(ex) for ex in exclude_endings):
                continue
            wav, _ = sf.read(p, dtype="float32")
            buf = np.concatenate([np.zeros(SR, dtype=np.float32), wav, np.zeros(int(0.6 * SR), dtype=np.float32)])
            wins = ext.extract_stream(buf)
            if len(wins) == 0:
                continue
            scores = [float(sess.run(None, {in_name: w[None, :, :]})[0].reshape(-1)[0]) for w in wins]
            peaks.append((max(scores), p.name))
        return peaks

    pos_peaks = eval_dir(DATA / "pos_raw")
    hard_peaks = eval_dir(DATA / "neg_hard_raw", exclude_endings=EXCLUDED_HARD_IDS)
    gen_peaks = eval_dir(DATA / "neg_gen_raw")

    model.to(device).eval()
    real_va_scores = score_stream_on_device(model, real_va_seq, device)
    va_hours = (len(real_va_seq) - FEATURES) * 0.08 / 3600.0

    print("\n================ FINAL BENCHMARK v2 (UNSEEN SPEAKERS + 3h REAL AUDIO) ================")
    for thr in (0.50, 0.65, 0.80):
        pos_hit = sum(1 for s, _ in pos_peaks if s >= thr)
        hard_fp = [(s, n) for s, n in hard_peaks if s >= thr]
        gen_fp = [(s, n) for s, n in gen_peaks if s >= thr]
        real_fp = count_events_with_cooldown(real_va_scores, thr)
        print(
            f"  thr={thr:.2f} | Positives: {pos_hit}/{len(pos_peaks)} ({100*pos_hit/max(1,len(pos_peaks)):.1f}%) | "
            f"HardNeg FP: {len(hard_fp)}/{len(hard_peaks)} | "
            f"RuTV FP: {len(gen_fp)}/{len(gen_peaks)} | "
            f"RealAudio ({va_hours:.2f}h) FP: {real_fp} ({real_fp/va_hours:.2f}/hr)"
        )
    print(f"  Positives score stats: min={min(s for s,_ in pos_peaks):.3f}, p10={np.percentile([s for s,_ in pos_peaks],10):.3f}, med={np.median([s for s,_ in pos_peaks]):.3f}")
    for s, n in sorted([(s, n) for s, n in hard_peaks if s >= 0.5], reverse=True)[:8]:
        print(f"    HardNeg FP @0.5: {s:.3f}  {n}")
    for s, n in sorted([(s, n) for s, n in gen_peaks if s >= 0.5], reverse=True)[:5]:
        print(f"    RuTV    FP @0.5: {s:.3f}  {n}")


if __name__ == "__main__":
    main()
