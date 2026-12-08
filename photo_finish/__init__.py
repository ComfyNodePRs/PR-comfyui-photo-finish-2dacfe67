from typing_extensions import override

from comfy_api.latest import ComfyExtension, io


class PhotoFinishExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        from . import finish, pipeline, restore
        return [*restore.NODES, *finish.NODES, *pipeline.NODES]


async def comfy_entrypoint() -> PhotoFinishExtension:
    return PhotoFinishExtension()
