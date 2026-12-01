"""Runpod Serverless の入口。契約は contract.py、生成は generate.py。"""

import logging

import runpod

import contract
import generate

logging.basicConfig(level=logging.INFO, format="%(filename)-16s:%(lineno)-4d %(asctime)s %(message)s")

generate.warm_up()  # ComfyUI を裏で起動しておく。最初のジョブが起動完了を待つ


def handler(job: dict) -> dict:
    return contract.run_job(job.get("input"), generate.generate)


# このままモジュール直下に置く。Runpod の GitHub 連携はこの呼び出しを静的に探しており、
# 関数や try の中に入れると「handler not found」でデプロイできない。
runpod.serverless.start({"handler": handler})
