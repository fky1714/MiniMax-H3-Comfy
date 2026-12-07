"""Web アプリ（Cloudflare Workers）との入出力契約。

入力検証 → 入力画像の取得 → 生成 → ffmpeg 後処理 → 署名 URL へ PUT → 結果、の順に進める。
生成そのものは generate.py の generate() に任せ、ここはモデルにも ComfyUI にも依存しない。

このワーカーは R2 の鍵も API キーも持たない。書き込み先はジョブごとの署名 URL だけ。
可否の判定（モデレーション）もしない。Workers 側が判定用一覧画像を見て決める。

戻り値に `error` というキーは使わない。runpod SDK が最上位の `error` を取り出して
ジョブ全体を FAILED 扱いにし、output が失われるため（既存ワーカーの errors.py 参照）。
失敗は {"status": "error", "error_code": ..., "message": ...} を output として返す。
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from typing import Callable
from urllib.parse import urlparse

import requests

import media

logger = logging.getLogger("webapp-worker")

MODEL_VERSION = os.getenv("MODEL_VERSION", "minimax-h3-unknown")
ALLOW_HTTP_URLS = os.getenv("ALLOW_HTTP_URLS", "0") == "1"  # ローカル試験専用
MAX_INPUT_IMAGE_BYTES = 10 * 1024 * 1024
MAX_PROMPT_CHARS = 2000
DOWNLOAD_TIMEOUT_S = 20
UPLOAD_TIMEOUT_S = 120
UPLOAD_ATTEMPTS = 3

TYPES = ("t2v", "i2v", "r2v", "image")
MAX_REF_IMAGES = 9  # MiniMaxH3ReferenceToVideo の参照画像の上限
RESOLUTIONS = ("480p", "768p", "1080p")
ASPECTS = ("9:16", "16:9", "1:1")
DURATIONS = (5, 10)

# 署名する側（Workers）も同じ Content-Type で署名する。変えるときは両方そろえる。
CONTENT_TYPES = {
    "video_put_url": "video/mp4",
    "thumb_put_url": "image/jpeg",
    "last_frame_put_url": "image/png",
    "sheet_put_url": "image/jpeg",
    "image_put_url": "image/png",
}
VIDEO_OUTPUTS = ("video_put_url", "thumb_put_url", "last_frame_put_url", "sheet_put_url")
IMAGE_OUTPUTS = ("image_put_url", "thumb_put_url")

_first_job = True
_first_job_lock = threading.Lock()  # ジョブを同時に2件受けるので、1件目の判定を取り合わない


class JobError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


# -- 入力検証 ─────────────────────────────────────────────────────────────────

def _check_url(value, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise JobError("invalid_input", f"{name} is required")
    scheme = urlparse(value).scheme
    if scheme != "https" and not (ALLOW_HTTP_URLS and scheme == "http"):
        raise JobError("invalid_input", f"{name} must be an https URL")
    return value


def validate(inp) -> dict:
    if not isinstance(inp, dict):
        raise JobError("invalid_input", "input must be an object")

    job_type = inp.get("type")
    if job_type not in TYPES:
        raise JobError("invalid_input", f"type must be one of {TYPES}")

    prompt = inp.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise JobError("invalid_input", "prompt is required")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise JobError("invalid_input", f"prompt exceeds {MAX_PROMPT_CHARS} chars")

    resolution = inp.get("resolution")
    if resolution not in RESOLUTIONS:
        raise JobError("invalid_input", f"resolution must be one of {RESOLUTIONS}")
    aspect = inp.get("aspect")
    if aspect not in ASPECTS:
        raise JobError("invalid_input", f"aspect must be one of {ASPECTS}")

    seed = inp.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise JobError("invalid_input", "seed must be a non-negative integer")

    steps = inp.get("steps", 8)
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 60:
        raise JobError("invalid_input", "steps must be an integer between 1 and 60")

    duration = None
    if job_type != "image":
        duration = inp.get("duration_s")
        if isinstance(duration, bool) or duration not in DURATIONS:
            raise JobError("invalid_input", f"duration_s must be one of {DURATIONS}")

    input_image_url = None
    last_image_url = None
    if job_type == "i2v":
        input_image_url = _check_url(inp.get("input_image_url"), "input_image_url")
        # 終端フレーム(任意)。指定すると、入力画像から始まりこの画像で終わる動画になる
        if inp.get("last_image_url") is not None:
            last_image_url = _check_url(inp.get("last_image_url"), "last_image_url")

    # 参照画像から作る(R2V)。プロンプトでは並び順に <Picture 1> 〜 <Picture 9> で指す
    ref_image_urls: list[str] = []
    # 画像生成でも任意で受け取る(参照画像つきの生成・編集)。無ければ文章だけから作る
    # R2V も参照なしを受け付ける(文章だけから作る)
    if job_type in ("r2v", "image") and inp.get("ref_image_urls") is not None:
        refs = inp.get("ref_image_urls")
        if not isinstance(refs, list) or not 1 <= len(refs) <= MAX_REF_IMAGES:
            raise JobError("invalid_input", f"ref_image_urls must be a list of 1 to {MAX_REF_IMAGES} URLs")
        ref_image_urls = [_check_url(u, f"ref_image_urls[{i}]") for i, u in enumerate(refs)]

    output = inp.get("output")
    if not isinstance(output, dict):
        raise JobError("invalid_input", "output must be an object")
    names = IMAGE_OUTPUTS if job_type == "image" else VIDEO_OUTPUTS
    urls = {name: _check_url(output.get(name), f"output.{name}") for name in names}

    return {
        "job_id": str(inp.get("job_id") or "unknown"),
        "type": job_type,
        "prompt": prompt,
        "resolution": resolution,
        "aspect": aspect,
        "duration_s": duration,
        "steps": steps,
        "seed": seed,
        "input_image_url": input_image_url,
        "input_image_path": None,
        "last_image_url": last_image_url,
        "last_image_path": None,
        "ref_image_urls": ref_image_urls,
        "ref_image_paths": [],
        "output": urls,
    }


# -- 入出力 ───────────────────────────────────────────────────────────────────

_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", ".png"),
    (b"\xff\xd8\xff", ".jpg"),
)


def _sniff_ext(head: bytes) -> str | None:
    for magic, ext in _MAGIC:
        if head.startswith(magic):
            return ext
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp"
    return None


def download_input_image(url: str, workdir: str, name: str = "input") -> str:
    try:
        with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT_S) as r:
            if r.status_code != 200:
                raise JobError("input_fetch_failed", f"input image GET returned {r.status_code}")
            data = bytearray()
            for chunk in r.iter_content(64 * 1024):
                data += chunk
                if len(data) > MAX_INPUT_IMAGE_BYTES:
                    raise JobError("input_fetch_failed", "input image exceeds 10MB")
    except requests.RequestException as e:
        raise JobError("input_fetch_failed", f"input image GET failed: {type(e).__name__}") from e
    ext = _sniff_ext(bytes(data[:16]))
    if ext is None:
        raise JobError("input_fetch_failed", "input image is not PNG/JPEG/WebP")
    path = os.path.join(workdir, f"{name}{ext}")
    with open(path, "wb") as f:
        f.write(data)
    return path


def put_file(url: str, path: str, content_type: str) -> None:
    """署名 URL へ PUT。5xx と通信エラーだけ再試行する（4xx は署名不一致なので繰り返しても通らない）。"""
    last = ""
    for attempt in range(UPLOAD_ATTEMPTS):
        try:
            with open(path, "rb") as f:
                r = requests.put(
                    url, data=f, timeout=UPLOAD_TIMEOUT_S,
                    headers={"Content-Type": content_type, "Content-Length": str(os.path.getsize(path))},
                )
            if 200 <= r.status_code < 300:
                return
            last = f"HTTP {r.status_code}"
            if r.status_code < 500:
                break
        except requests.RequestException as e:
            last = type(e).__name__
        time.sleep(1 + attempt)
    # URL は署名を含むのでログにもメッセージにも出さない
    raise JobError("upload_failed", f"PUT failed ({last})")


# -- ジョブ本体 ───────────────────────────────────────────────────────────────

def _run(job: dict, generate: Callable[[dict, str], str], workdir: str) -> dict:
    if job["type"] == "i2v":
        job["input_image_path"] = download_input_image(job["input_image_url"], workdir)
        if job.get("last_image_url"):
            job["last_image_path"] = download_input_image(job["last_image_url"], workdir, "last")
    if job["type"] in ("r2v", "image") and job["ref_image_urls"]:
        job["ref_image_paths"] = [download_input_image(u, workdir, f"ref{i}") for i, u in enumerate(job["ref_image_urls"])]

    try:
        out_path = generate(job, workdir)
    except JobError:
        raise
    except NotImplementedError as e:
        raise JobError("unsupported_type", str(e) or "not supported on this worker") from e
    except Exception as e:
        logger.exception("generation failed")
        raise JobError("generation_failed", f"{type(e).__name__}: {e}"[:500]) from e
    if not out_path or not os.path.isfile(out_path) or os.path.getsize(out_path) == 0:
        raise JobError("generation_failed", "generator produced no output file")

    urls = job["output"]
    try:
        if job["type"] == "image":
            thumb = os.path.join(workdir, "thumb.jpg")
            width, height = media.image_thumb(out_path, thumb)
            files = [("image_put_url", out_path), ("thumb_put_url", thumb)]
            result = {"image": {"bytes": os.path.getsize(out_path), "width": width, "height": height}}
        else:
            info = media.probe(out_path)
            thumb = os.path.join(workdir, "thumb.jpg")
            last = os.path.join(workdir, "last.png")
            sheet = os.path.join(workdir, "sheet.jpg")
            media.make_thumb(out_path, thumb, info)
            media.make_last_frame(out_path, last, info)
            media.make_sheet(out_path, sheet, info)
            # 動画を最後に置く。途中で失敗したとき、本体だけ R2 に残るのを避ける
            files = [
                ("sheet_put_url", sheet), ("thumb_put_url", thumb),
                ("last_frame_put_url", last), ("video_put_url", out_path),
            ]
            result = {"video": {
                "bytes": os.path.getsize(out_path), "width": info["width"],
                "height": info["height"], "fps": info["fps"],
            }}
    except media.MediaError as e:
        logger.exception("postprocess failed")
        raise JobError("postprocess_failed", str(e)[:500]) from e

    for name, path in files:
        put_file(urls[name], path, CONTENT_TYPES[name])
    return result


def run_job(inp, generate: Callable[[dict, str], str]) -> dict:
    """Runpod の input を受け取り、Runpod の output を返す。例外は投げない。"""
    global _first_job
    with _first_job_lock:
        cold_start, _first_job = _first_job, False
    started = time.monotonic()
    job_id = inp.get("job_id") if isinstance(inp, dict) else None

    def finish(body: dict) -> dict:
        return {
            **body,
            "job_id": job_id,
            "exec_ms": int((time.monotonic() - started) * 1000),
            "cold_start": cold_start,
            "model_version": MODEL_VERSION,
        }

    try:
        job = validate(inp)
        with tempfile.TemporaryDirectory(prefix="job_") as workdir:
            result = _run(job, generate, workdir)
        return finish({"status": "ok", "seed": job["seed"], **result})
    except JobError as e:
        logger.warning("job %s failed: %s %s", job_id, e.code, e.message)
        return finish({"status": "error", "error_code": e.code, "message": e.message})
    except Exception as e:  # 想定外。Workers 側は failed として返却する
        logger.exception("job %s crashed", job_id)
        return finish({"status": "error", "error_code": "internal", "message": type(e).__name__})
