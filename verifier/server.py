#!/usr/bin/env python3
"""Second-stage LAN wake-word verifier for «Домовой» using GigaAM-v3-CTC (INT8)."""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import re
import shutil
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import onnx_asr
import onnxruntime as ort
from aiohttp import web

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("domovoy-verify")

SAMPLE_RATE = 16000
MAX_AUDIO_BYTES = SAMPLE_RATE * 2 * 4  # 4.0 s max (128,000 bytes)
MIN_AUDIO_BYTES = SAMPLE_RATE * 2 // 4  # 0.25 s min (8,000 bytes)
MAX_CONCURRENT_REQUESTS = 2  # 1 running + at most 1 queued; excess gets immediate 503
READ_TIMEOUT_S = 0.35
INFER_WAIT_TIMEOUT_S = 0.40
MAX_SAVED_SAMPLES = 300
MAX_SAVED_BYTES = 25 * 1024 * 1024  # 25 MiB cap for archive pairs
MIN_FREE_DISK_BYTES = 500 * 1024 * 1024  # Skip archiving if <500 MiB free
SAMPLE_QUEUE_MAX = 16

SAVE_SAMPLES = os.environ.get("DOMOVOY_SAVE_SAMPLES", "0").lower() in ("1", "true", "yes")
SAMPLES_DIR = Path(os.environ.get("DOMOVOY_SAMPLES_DIR", "/var/lib/domovoy-verify/samples"))
THREADS = int(os.environ.get("DOMOVOY_ORT_THREADS", "4"))
PORT = int(os.environ.get("DOMOVOY_PORT", "10210"))
HOST = os.environ.get("DOMOVOY_HOST", "127.0.0.1")

# Exact Unicode token "домовой" plus observed CTC phonetic near-misses under music/AEC
# (allows commands right after the wake word; rejects "головой", "домовые", "домовым",
# "домового", "домой", "домофон", "дом", etc.).
WAKE_RE = re.compile(
    r"(?<!\w)(?:домовой|домавой|домомой|доловой|сомовой|амовой|хомовой|холовой)(?!\w)",
    re.IGNORECASE,
)

MODEL: Any = None
INFER_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="ort-infer")
ACTIVE_INFER_FUTURE: asyncio.Future[Any] | None = None
INFER_LOCK = asyncio.Lock()
IN_FLIGHT = 0
SAMPLE_SEQ = 0
STATS = {"total": 0, "accepted": 0, "rejected": 0, "busy": 0, "started_at": time.time()}


def matches_wake(text: str) -> bool:
    return bool(WAKE_RE.search(text or ""))


def load_model() -> Any:
    so = ort.SessionOptions()
    so.intra_op_num_threads = THREADS
    so.inter_op_num_threads = 1
    t0 = time.perf_counter()
    m = onnx_asr.load_model("gigaam-v3-ctc", quantization="int8", sess_options=so)
    _ = m.recognize(np.zeros(SAMPLE_RATE, dtype=np.float32), sample_rate=SAMPLE_RATE)
    log.info("Loaded gigaam-v3-ctc (int8, threads=%d) in %.2fs", THREADS, time.perf_counter() - t0)
    return m


def _cleanup_samples_dir() -> bool:
    """Ensure sample directory permissions (0750, no group-write or world access) and remove
    incomplete/orphan files on startup. Returns False (disabling voice archiving) on any error."""
    try:
        SAMPLES_DIR.mkdir(mode=0o750, parents=True, exist_ok=True)
        os.chmod(SAMPLES_DIR, 0o750)
        mode = SAMPLES_DIR.stat().st_mode & 0o777
        if (mode & 0o027) != 0:
            log.error(
                "Disabling voice sample archive: %s has unsafe mode %04o",
                SAMPLES_DIR,
                mode,
            )
            return False
        for tmp in SAMPLES_DIR.glob("*.tmp"):
            tmp.unlink(missing_ok=True)
        wav_stems = {p.stem for p in SAMPLES_DIR.glob("*.wav")}
        json_stems = {p.stem for p in SAMPLES_DIR.glob("*.json")}
        for stem in wav_stems - json_stems:
            (SAMPLES_DIR / f"{stem}.wav").unlink(missing_ok=True)
        for stem in json_stems - wav_stems:
            (SAMPLES_DIR / f"{stem}.json").unlink(missing_ok=True)
        return True
    except OSError as exc:
        log.error("Disabling voice sample archive: failed to secure %s: %s", SAMPLES_DIR, exc)
        return False


def _prune_samples_locked(reserve_bytes: int) -> bool:
    """Enforce count, byte, and free-space limits BEFORE writing a new sample pair."""
    try:
        wavs = sorted(SAMPLES_DIR.glob("*.wav"))
        pairs: list[tuple[Path, Path, int]] = []
        total_bytes = 0
        for wp in wavs:
            jp = wp.with_suffix(".json")
            if not jp.exists():
                wp.unlink(missing_ok=True)
                continue
            sz = wp.stat().st_size + jp.stat().st_size
            pairs.append((wp, jp, sz))
            total_bytes += sz

        # Remove oldest pairs until both count and byte caps allow the new entry.
        idx = 0
        while idx < len(pairs) and (
            (len(pairs) - idx) >= MAX_SAVED_SAMPLES
            or (total_bytes + reserve_bytes) > MAX_SAVED_BYTES
        ):
            wp, jp, sz = pairs[idx]
            wp.unlink(missing_ok=True)
            jp.unlink(missing_ok=True)
            total_bytes -= sz
            idx += 1

        # Remove any stray orphan json files too.
        live_stems = {wp.stem for wp, _, _ in pairs[idx:]}
        for jp in SAMPLES_DIR.glob("*.json"):
            if jp.stem not in live_stems:
                jp.unlink(missing_ok=True)

        usage = shutil.disk_usage(SAMPLES_DIR)
        if usage.free < MIN_FREE_DISK_BYTES + reserve_bytes:
            log.warning("Skipping sample archive: low free disk (%d MiB)", usage.free // (1024 * 1024))
            return False
        return True
    except Exception as exc:
        log.warning("Failed to prune samples: %s", exc)
        return False


def _save_sample_sync(base: str, pcm_bytes: bytes, meta: dict[str, Any]) -> None:
    try:
        meta_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")
        reserve = len(pcm_bytes) + 64 + len(meta_bytes)
        if not _prune_samples_locked(reserve):
            return
        wav_tmp = SAMPLES_DIR / f"{base}.wav.tmp"
        json_tmp = SAMPLES_DIR / f"{base}.json.tmp"
        wav_path = SAMPLES_DIR / f"{base}.wav"
        json_path = SAMPLES_DIR / f"{base}.json"
        with wave.open(str(wav_tmp), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm_bytes)
        json_tmp.write_bytes(meta_bytes)
        os.chmod(wav_tmp, 0o640)
        os.chmod(json_tmp, 0o640)
        os.replace(wav_tmp, wav_path)
        os.replace(json_tmp, json_path)
    except Exception as exc:
        log.warning("Failed to save sample %s: %s", base, exc)
        for p in (SAMPLES_DIR / f"{base}.wav.tmp", SAMPLES_DIR / f"{base}.json.tmp"):
            p.unlink(missing_ok=True)


async def _sample_writer_loop(
    queue: asyncio.Queue[tuple[str, bytes, dict[str, Any]] | None],
) -> None:
    while True:
        item = await queue.get()
        try:
            if item is None:
                return
            base, pcm_bytes, meta = item
            await asyncio.to_thread(_save_sample_sync, base, pcm_bytes, meta)
        finally:
            queue.task_done()


def _infer_sync(pcm_bytes: bytes) -> tuple[bool, str, float, float]:
    t0 = time.perf_counter()
    arr = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-5:
        return False, "", 0.0, (time.perf_counter() - t0) * 1000.0
    norm = arr * (0.7 / peak)
    padded = np.concatenate([norm, np.zeros(int(SAMPLE_RATE * 0.16), dtype=np.float32)])
    txt = str(MODEL.recognize(padded, sample_rate=SAMPLE_RATE) or "").strip()
    accept = matches_wake(txt)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return accept, txt, peak, dt_ms


async def _run_serialized_infer(pcm_bytes: bytes) -> tuple[bool, str, float, float]:
    """Serialize ONNX inference on the dedicated 1-worker executor so cancelling an HTTP
    request NEVER releases the inference slot until the background call finishes."""
    global ACTIVE_INFER_FUTURE
    loop = asyncio.get_running_loop()
    async with INFER_LOCK:
        # If a previous caller timed out/cancelled while ONNX was still running, wait for it
        # before starting the next call so ONNX Runtime never overlaps two inferences.
        if ACTIVE_INFER_FUTURE is not None and not ACTIVE_INFER_FUTURE.done():
            await asyncio.shield(ACTIVE_INFER_FUTURE)
        fut = loop.run_in_executor(INFER_EXECUTOR, _infer_sync, pcm_bytes)
        ACTIVE_INFER_FUTURE = fut
        try:
            return await asyncio.shield(fut)
        finally:
            if fut.done() and ACTIVE_INFER_FUTURE is fut:
                ACTIVE_INFER_FUTURE = None


async def handle_health(_request: web.Request) -> web.Response:
    return web.json_response({"ok": MODEL is not None, "model": "gigaam-v3-ctc-int8", **STATS})


async def handle_verify(request: web.Request) -> web.Response:
    global IN_FLIGHT, SAMPLE_SEQ
    if IN_FLIGHT >= MAX_CONCURRENT_REQUESTS:
        STATS["busy"] += 1
        return web.json_response({"accept": False, "reason": "busy"}, status=503)

    IN_FLIGHT += 1
    t_req = time.perf_counter()
    try:
        try:
            raw = await asyncio.wait_for(request.read(), timeout=READ_TIMEOUT_S)
        except asyncio.TimeoutError:
            return web.json_response({"accept": False, "reason": "read_timeout"}, status=408)

        if len(raw) < MIN_AUDIO_BYTES or len(raw) > MAX_AUDIO_BYTES or (len(raw) % 2) != 0:
            return web.json_response(
                {"accept": False, "reason": "bad_length", "bytes": len(raw)},
                status=400,
            )

        q = request.rel_url.query
        try:
            accept, txt, peak, infer_ms = await asyncio.wait_for(
                _run_serialized_infer(raw), timeout=INFER_WAIT_TIMEOUT_S
            )
        except asyncio.TimeoutError:
            STATS["busy"] += 1
            return web.json_response({"accept": False, "reason": "infer_timeout"}, status=503)

        total_ms = (time.perf_counter() - t_req) * 1000.0
        STATS["total"] += 1
        if accept:
            STATS["accepted"] += 1
        else:
            STATS["rejected"] += 1

        SAMPLE_SEQ += 1
        ms_now = int(time.time() * 1000)
        tag = "acc" if accept else "rej"
        base = f"{ms_now}_{SAMPLE_SEQ:06d}_{tag}"

        meta = {
            "id": base,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "accept": accept,
            "text": txt,
            "infer_ms": round(infer_ms, 1),
            "total_ms": round(total_ms, 1),
            "peak": round(peak, 5),
            "duration_s": round(len(raw) / (SAMPLE_RATE * 2), 2),
            "score": q.get("score", ""),
            "level_db": q.get("level_db", ""),
            "floor_db": q.get("floor_db", ""),
            "snr_db": q.get("snr_db", ""),
            "spk_quiet": q.get("spk_quiet", ""),
            "station": q.get("station", ""),
            "cand_id": q.get("cand_id", ""),
        }
        log.info(
            "VERIFY %s id=%s text=%r infer=%.1fms total=%.1fms dur=%.2fs score=%s level=%s floor=%s snr=%s spk_quiet=%s",
            "ACCEPT" if accept else "REJECT",
            base,
            txt,
            infer_ms,
            total_ms,
            meta["duration_s"],
            meta["score"],
            meta["level_db"],
            meta["floor_db"],
            meta["snr_db"],
            meta["spk_quiet"],
        )
        queue: asyncio.Queue[Any] | None = request.app.get("sample_queue")
        if queue is not None:
            try:
                queue.put_nowait((base, raw, meta))
            except asyncio.QueueFull:
                log.warning("Sample writer queue full; dropping archive for %s", base)

        return web.json_response({"accept": accept, "text": txt, "infer_ms": round(infer_ms, 1)})
    finally:
        IN_FLIGHT -= 1


async def on_startup(app: web.Application) -> None:
    if SAVE_SAMPLES and _cleanup_samples_dir():
        queue: asyncio.Queue[tuple[str, bytes, dict[str, Any]] | None] = asyncio.Queue(
            maxsize=SAMPLE_QUEUE_MAX
        )
        app["sample_queue"] = queue
        app["writer_task"] = asyncio.create_task(_sample_writer_loop(queue))
    else:
        app["sample_queue"] = None
        app["writer_task"] = None


async def on_cleanup(app: web.Application) -> None:
    queue: asyncio.Queue[Any] | None = app.get("sample_queue")
    writer: asyncio.Task[Any] | None = app.get("writer_task")
    if queue is not None and writer is not None:
        try:
            await asyncio.wait_for(queue.put(None), timeout=1.0)
            await asyncio.wait_for(writer, timeout=3.0)
        except Exception:
            writer.cancel()
    INFER_EXECUTOR.shutdown(wait=False)


def main() -> None:
    global MODEL
    MODEL = load_model()
    app = web.Application(client_max_size=MAX_AUDIO_BYTES + 4096)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/health", handle_health)
    app.router.add_post("/verify", handle_verify)
    web.run_app(app, host=HOST, port=PORT, access_log=None)


if __name__ == "__main__":
    main()
