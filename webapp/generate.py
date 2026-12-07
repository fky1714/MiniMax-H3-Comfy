"""生成の差し替え口。generate(job, workdir) -> 出力ファイルのパス。

既存ワーカー fky1714/MiniMax-H3-Comfy の src/handler.py と同じ手順で ComfyUI を動かす:
Model Cache を models/ にリンク → ComfyUI をサブプロセスで起動 → 入力画像を
/upload/image → workflow.build_workflow() のグラフを /prompt に投入 → WebSocket で
完了を待つ → /history と /view で mp4 を取り出す。

既存の src/handler.py は import できない（モジュール直下で runpod.serverless.start() が
走る）ため、起動まわりだけここに同じ内容を持つ。それ以外は既存の src.* をそのまま使う。
src.* の import は関数の中で行い、GPU も ComfyUI もない環境でこのファイルを読み込めるようにしてある。

【未検証】このファイルは GPU 上で一度も実行していない。既存リポの関数の引数と戻り値は
ソースを読んで合わせたが、実機での確認が要る（README の「未検証の点」）。

画像生成（type: "image"）はモデル未確定のため NotImplementedError を返す。
contract.py がこれを error_code "unsupported_type" に変換する。
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading

logger = logging.getLogger("webapp-worker")

# 契約の (resolution, aspect) → 既存ワーカーの (width, height)。
# 480p/768p の横長・縦長と 768p の正方形は既存 config.RESOLUTION_PRESETS と同じ値。
# 480p の正方形は既存にプリセットがなく、画素数が近い 32 の倍数を置いた（未検証）。
SIZES = {
    ("480p", "16:9"): (960, 544),
    ("480p", "9:16"): (544, 960),
    ("480p", "1:1"): (704, 704),
    ("768p", "16:9"): (1344, 768),
    ("768p", "9:16"): (768, 1344),
    ("768p", "1:1"): (992, 992),
    # 1080p(FHD)。未検証: 一度も生成していない。処理時間・VRAM・画質(Turbo LoRA は 768p 向け)を要確認
    ("1080p", "16:9"): (1920, 1088),
    ("1080p", "9:16"): (1088, 1920),
    ("1080p", "1:1"): (1440, 1440),
}

_ready = threading.Event()
_boot_error: BaseException | None = None
_process: subprocess.Popen | None = None
_client = None
_started = False


def _boot() -> None:
    """既存 src/handler.py の _boot_comfy_bg と同じ。"""
    global _boot_error, _process, _client
    try:
        from src import config, prefetch
        from src.comfy_client import ComfyClient
        from src.model_link import SUBDIRS, link_model_cache

        _client = ComfyClient(host=config.COMFY_HOST, port=config.COMFY_PORT)
        snapshot_root = link_model_cache(os.path.join(config.COMFY_DIR, "models"))
        if config.PREFETCH_MODELS:
            # モデルファイルを並列に読んでページキャッシュに載せる。ComfyUI の起動(約8秒)と重なる
            prefetch.start(snapshot_root, SUBDIRS, config.PREFETCH_THREADS)
        # --fast-disk / --disable-api-nodes などは既存の src/config.py の設定に従う
        args = [sys.executable, "main.py", "--listen", config.COMFY_HOST, "--port", str(config.COMFY_PORT),
                *config.comfy_cli_args()]
        _process = subprocess.Popen(
            args, cwd=config.COMFY_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        threading.Thread(target=_pipe_logs, daemon=True).start()
        _client.wait_until_alive(config.COMFY_BOOT_TIMEOUT_S)
        logger.info("ComfyUI is up.")
    except BaseException as e:  # 起動失敗は最初のジョブで generation_failed として返す
        _boot_error = e
        logger.exception("ComfyUI boot failed")
    finally:
        _ready.set()


def _pipe_logs() -> None:
    if _process is None or _process.stdout is None:
        return
    for line in _process.stdout:
        logger.info("[comfyui] %s", line.rstrip())


def warm_up() -> None:
    """ComfyUI の起動を裏で始める。handler.py が import 時に 1 回呼ぶ。"""
    global _started
    if _started:
        return
    _started = True
    threading.Thread(target=_boot, name="comfy-boot", daemon=True).start()


def _wait_ready() -> None:
    warm_up()
    _ready.wait()
    if _boot_error is not None:
        raise RuntimeError(f"ComfyUI failed to start: {_boot_error}")
    if _process is not None and _process.poll() is not None:
        raise RuntimeError(f"ComfyUI process exited early (code {_process.returncode})")


def generate(job: dict, workdir: str) -> str:
    """contract.validate() 済みの job から動画を作り、workdir 内の mp4 のパスを返す。

    job の主なキー: job_id, type, prompt, resolution, aspect, duration_s, steps, seed,
    input_image_path（i2v のときだけ、ダウンロード済みのローカルパス）、
    last_image_path（i2v で終端フレームを指定したときだけ）。
    """
    if job["type"] == "image":
        raise NotImplementedError("image generation is not available on this worker yet")

    from src import config as _mode_config

    # R2V は専用のエンドポイント(WORKER_MODE=r2v、参照用のモデル)でだけ動く。逆も同じ
    is_r2v = job["type"] == "r2v"
    if is_r2v != (_mode_config.WORKER_MODE == "r2v"):
        raise NotImplementedError(f"type {job['type']!r} is not served by this endpoint (WORKER_MODE={_mode_config.WORKER_MODE})")

    from PIL import Image

    from src import config
    from src.comfy_client import new_client_id
    from src.image import preprocess_image
    from src.workflow import OUTPUT_NODE_ID, VAE_VIDEO_FILES, build_workflow

    _wait_ready()

    video_vae = config.VIDEO_VAE_DEFAULT
    if not os.path.exists(os.path.join(config.COMFY_DIR, "models", "vae", VAE_VIDEO_FILES[video_vae])):
        raise RuntimeError(f"video VAE {video_vae!r} is missing from the Model Cache snapshot")

    width, height = SIZES[(job["resolution"], job["aspect"])]

    first_name = None
    last_name = None
    if job["type"] == "i2v":
        # 既存 _prepare_images と同じ: 目標の画素数を保ったまま入力画像の縦横比に合わせる。
        # そのため I2V の出力サイズは aspect の指定ではなく入力画像の縦横比で決まる。
        with Image.open(job["input_image_path"]) as src_img:
            img = preprocess_image(src_img.convert("RGB"), width, height, config.MOD_VALUE)
        width, height = img.size
        resized = os.path.join(workdir, "first.png")
        img.save(resized, format="PNG")
        with open(resized, "rb") as f:
            first_name = _client.upload_image(f.read(), f"{job['job_id']}_first.png")
        if job.get("last_image_path"):
            # 既存 _prepare_images と同じ: 終端フレームは先頭フレームで決まった大きさに合わせる
            with Image.open(job["last_image_path"]) as src_img:
                last_img = preprocess_image(src_img.convert("RGB"), width, height, config.MOD_VALUE)
            resized_last = os.path.join(workdir, "last_frame_in.png")
            last_img.save(resized_last, format="PNG")
            with open(resized_last, "rb") as f:
                last_name = _client.upload_image(f.read(), f"{job['job_id']}_last.png")

    if is_r2v:
        from src.workflow import build_r2v_workflow

        # 既存 _prepare_ref_images と同じ: 元の大きさのまま渡す(縮小はノード側が ref_image_size に従って行う)
        ref_names = []
        for i, path in enumerate(job["ref_image_paths"]):
            with Image.open(path) as src_img:
                png = os.path.join(workdir, f"ref{i}_in.png")
                src_img.convert("RGB").save(png, format="PNG")
            with open(png, "rb") as f:
                ref_names.append(_client.upload_image(f.read(), f"{job['job_id']}_ref{i}.png"))
        workflow = build_r2v_workflow(
            prompt=job["prompt"],
            width=width,
            height=height,
            seconds=job["duration_s"],
            seed=job["seed"],
            ref_image_names=ref_names,
            turbo=True,  # 8ステップの Turbo LoRA。価格と待ち時間はこの前提で決めている
            steps=job["steps"],
            ref_image_size="match",
            scheduler="simple",
            mute=False,
            filename_prefix=f"minimax_h3/{job['job_id']}",
            attention=config.ATTENTION_BACKENDS[config.ATTENTION_DEFAULT],
            video_vae=video_vae,
            async_save=config.ASYNC_SAVE,
        )
        return _render(workflow, workdir)

    workflow = build_workflow(
        prompt=job["prompt"],
        width=width,
        height=height,
        seconds=job["duration_s"],
        seed=job["seed"],
        turbo_mode=config.TURBO_MODE,
        steps=job["steps"],
        first_frame_name=first_name,
        last_frame_name=last_name,
        mute=False,
        filename_prefix=f"minimax_h3/{job['job_id']}",
        attention=config.ATTENTION_BACKENDS[config.ATTENTION_DEFAULT],
        video_vae=video_vae,
        async_save=config.ASYNC_SAVE,
    )

    return _render(workflow, workdir)


def _render(workflow: dict, workdir: str) -> str:
    """ワークフローを ComfyUI に流し、出来た mp4 を workdir に書いてパスを返す。"""
    from src import config
    from src.comfy_client import new_client_id
    from src.workflow import OUTPUT_NODE_ID

    client_id = new_client_id()
    prompt_id = _client.queue(workflow, client_id)
    _client.wait_for_completion(prompt_id, client_id, config.COMFY_INFERENCE_TIMEOUT_S)

    out_path = os.path.join(workdir, "output.mp4")
    if config.ASYNC_SAVE:
        # ComfyUI は mp4 の書き出しを裏のスレッドに回して次のプロンプトへ進む。
        # 書き上がるのをここで待ち、ジョブの作業フォルダへ移す(ComfyUI の output/ に溜めない)
        src_path = _client.wait_output_file(
            prompt_id, OUTPUT_NODE_ID, os.path.join(config.COMFY_DIR, "output"), config.ASYNC_SAVE_TIMEOUT_S,
        )
        shutil.move(src_path, out_path)
    else:
        video_bytes = _client.fetch_output(prompt_id, OUTPUT_NODE_ID)
        with open(out_path, "wb") as f:
            f.write(video_bytes)
    return out_path
