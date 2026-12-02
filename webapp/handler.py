"""Runpod Serverless の入口。契約は contract.py、生成は generate.py。

1つのワーカーが同時に WORKER_CONCURRENCY 件(既定 2)のジョブを受ける。GPU を使う部分は
ComfyUI が自分のキューで1件ずつ順に流すので取り合いにはならず、あるジョブの後半
(mp4 の書き出し、ffmpeg の後処理、R2 へのアップロード。どれも CPU とネットワーク)が、
次のジョブのサンプリングの裏で進む。1件ずつしか来ないときは従来と同じ動き。
"""

import asyncio
import logging
import os

import runpod

import contract
import generate

logging.basicConfig(level=logging.INFO, format="%(filename)-16s:%(lineno)-4d %(asctime)s %(message)s")

WORKER_CONCURRENCY = max(1, int(os.getenv("WORKER_CONCURRENCY", "2")))

generate.warm_up()  # ComfyUI を裏で起動しておく。最初のジョブが起動完了を待つ


async def handler(job: dict) -> dict:
    # 同期の処理はスレッドで動かす(イベントループを塞ぐと、2件目のジョブを受け取れない)
    return await asyncio.to_thread(contract.run_job, job.get("input"), generate.generate)


def concurrency(current: int) -> int:
    return WORKER_CONCURRENCY


# このままモジュール直下に置く。Runpod の GitHub 連携はこの呼び出しを静的に探しており、
# 関数や try の中に入れると「handler not found」でデプロイできない。
runpod.serverless.start({"handler": handler, "concurrency_modifier": concurrency})
