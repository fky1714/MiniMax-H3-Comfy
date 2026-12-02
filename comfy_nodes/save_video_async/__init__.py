"""SaveVideoAsync: SaveVideo, but the mp4 is encoded on a background thread.

SaveVideo encodes the mp4 (PyAV, libx264 + AAC) inside the prompt, ~3 s of
CPU time at 480p/5s during which the GPU sits idle and ComfyUI cannot start
the next queued prompt. This node starts the very same encode —
VideoInput.save_to(), the call SaveVideo itself makes, with format auto ->
mp4 and codec auto — on a daemon thread and returns at once, so ComfyUI moves
on to the next prompt's sampling while the CPU encodes.

The file is written as "<name>.partial.mp4" and renamed to its final name
only when complete; on failure "<final>.error" holds the message. The worker
(src/comfy_client.py wait_output_file) waits for one of the two. The /history
entry lists the final filename immediately, the same shape SaveVideo reports.

One difference from SaveVideo: the prompt graph is not embedded as mp4
metadata (the worker never used it, and it carried the user's prompt text).
"""

import logging
import os
import threading

import folder_paths
from comfy_api.latest import ComfyExtension, Types, io, ui

logger = logging.getLogger(__name__)


class SaveVideoAsync(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SaveVideoAsync",
            display_name="Save Video (async)",
            category="video",
            description="Saves the video like SaveVideo, encoding it on a background thread.",
            inputs=[
                io.Video.Input("video"),
                io.String.Input("filename_prefix", default="video/ComfyUI"),
                io.Combo.Input("format", options=["auto", "mp4"], default="auto"),
            ],
            is_output_node=True,
            outputs=[],
        )

    @classmethod
    def execute(cls, video, filename_prefix, format="auto") -> io.NodeOutput:
        width, height = video.get_dimensions()
        folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory(), width, height
        )
        file = f"{filename}_{counter:05}_.mp4"
        final = os.path.join(folder, file)
        partial = final[: -len(".mp4")] + ".partial.mp4"

        def encode():
            try:
                video.save_to(partial, format=Types.VideoContainer("mp4"), codec=Types.VideoCodec("auto"))
                os.replace(partial, final)
            except BaseException as e:  # noqa: BLE001  reported to the worker through the .error file
                logger.exception("SaveVideoAsync failed for %s", final)
                try:
                    os.remove(partial)
                except OSError:
                    pass
                with open(final + ".error", "w") as f:
                    f.write(f"{type(e).__name__}: {e}")

        threading.Thread(target=encode, name="save-video-async", daemon=True).start()
        return io.NodeOutput(ui=ui.PreviewVideo([ui.SavedResult(file, subfolder, io.FolderType.output)]))


class _Extension(ComfyExtension):
    async def get_node_list(self):
        return [SaveVideoAsync]


async def comfy_entrypoint() -> _Extension:
    return _Extension()
