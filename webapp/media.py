"""ffmpeg/ffprobe による後処理（GPU 不要）。

- probe():       幅・高さ・fps・フレーム数
- make_thumb():  先頭フレームの JPEG（長辺 THUMB_MAX 以下）
- make_last_frame(): 最終フレームの PNG（原寸。次の I2V の入力に使う）
- make_sheet():  等間隔 6 フレームを 3x2 に並べた判定用一覧 JPEG（長辺 1200 以下）
- image_thumb(): 画像ジョブ用のサムネイル
"""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction

SHEET_COLS = 3
SHEET_ROWS = 2
SHEET_MAX_SIDE = 1200
THUMB_MAX = 640
FFMPEG_TIMEOUT_S = 120


class MediaError(Exception):
    pass


def _run(cmd: list[str]) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=FFMPEG_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise MediaError(f"{cmd[0]} failed to run: {e}") from e
    if p.returncode != 0:
        raise MediaError(f"{cmd[0]} exited {p.returncode}: {p.stderr[-500:]}")
    return p.stdout


def probe(path: str) -> dict:
    """{"width", "height", "fps", "frames"} を返す。frames は実デコードで数える。"""
    out = _run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames",
        "-of", "json", path,
    ])
    try:
        s = json.loads(out)["streams"][0]
        fps = float(Fraction(s["avg_frame_rate"])) if s.get("avg_frame_rate") not in (None, "0/0") else 0.0
        info = {
            "width": int(s["width"]),
            "height": int(s["height"]),
            "fps": round(fps, 3),
            "frames": int(s["nb_read_frames"]),
        }
    except (KeyError, IndexError, ValueError, ZeroDivisionError) as e:
        raise MediaError(f"cannot parse ffprobe output: {e}") from e
    if info["frames"] < 1:
        raise MediaError("video has no frames")
    return info


def _fit(width: int, height: int, max_side: int) -> tuple[int, int]:
    """長辺が max_side 以下になる偶数サイズ（拡大はしない）。"""
    scale = min(1.0, max_side / max(width, height))
    return max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2)


def make_thumb(video: str, out_jpg: str, info: dict) -> None:
    w, h = _fit(info["width"], info["height"], THUMB_MAX)
    _run([
        "ffmpeg", "-v", "error", "-y", "-i", video,
        "-vf", f"select=eq(n\\,0),scale={w}:{h}", "-frames:v", "1", "-q:v", "3", out_jpg,
    ])


def make_last_frame(video: str, out_png: str, info: dict) -> None:
    last = info["frames"] - 1
    # -fps_mode は ffmpeg 5.1 以降。イメージ(Ubuntu 22.04)の ffmpeg は 4.4 なので、両方で通る -vsync を使う
    _run([
        "ffmpeg", "-v", "error", "-y", "-i", video,
        "-vf", f"select=eq(n\\,{last})", "-vsync", "vfr", "-frames:v", "1", out_png,
    ])


def sheet_indices(frames: int, count: int = SHEET_COLS * SHEET_ROWS) -> list[int]:
    """先頭と最終を含む等間隔のフレーム番号。フレームが少なければ重複を許す。"""
    if frames <= 1:
        return [0] * count
    return [round(i * (frames - 1) / (count - 1)) for i in range(count)]


def sheet_cell_size(width: int, height: int) -> tuple[int, int]:
    scale = min(1.0, SHEET_MAX_SIDE / max(width * SHEET_COLS, height * SHEET_ROWS))
    return max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2)


def make_sheet(video: str, out_jpg: str, info: dict) -> None:
    idx = sheet_indices(info["frames"])
    cw, ch = sheet_cell_size(info["width"], info["height"])
    # 同じ番号が重なる短い動画でも 6 コマ埋まるよう、選んだ番号ごとに 1 入力ずつ取り出して並べる
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for _ in idx:
        cmd += ["-i", video]
    parts = [
        f"[{k}:v]select=eq(n\\,{n}),scale={cw}:{ch},setsar=1[f{k}]" for k, n in enumerate(idx)
    ]
    layout = "|".join(
        f"{(k % SHEET_COLS) * cw}_{(k // SHEET_COLS) * ch}" for k in range(len(idx))
    )
    parts.append(
        "".join(f"[f{k}]" for k in range(len(idx)))
        + f"xstack=inputs={len(idx)}:layout={layout}[out]"
    )
    cmd += ["-filter_complex", ";".join(parts), "-map", "[out]", "-frames:v", "1", "-q:v", "4", out_jpg]
    _run(cmd)


def image_size(path: str) -> tuple[int, int]:
    out = _run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "json", path,
    ])
    try:
        s = json.loads(out)["streams"][0]
        return int(s["width"]), int(s["height"])
    except (KeyError, IndexError, ValueError) as e:
        raise MediaError(f"cannot parse ffprobe output: {e}") from e


def image_thumb(image: str, out_jpg: str) -> tuple[int, int]:
    """画像ジョブ用サムネイル。元画像の (width, height) を返す。"""
    width, height = image_size(image)
    w, h = _fit(width, height, THUMB_MAX)
    _run(["ffmpeg", "-v", "error", "-y", "-i", image, "-vf", f"scale={w}:{h}", "-frames:v", "1", "-q:v", "3", out_jpg])
    return width, height
