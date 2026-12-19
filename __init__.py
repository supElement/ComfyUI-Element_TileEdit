import logging
import traceback

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]


def _register(name, cls, display):
    NODE_CLASS_MAPPINGS[name] = cls
    NODE_DISPLAY_NAME_MAPPINGS[name] = display


# --- 核心：一体化节点（稳定） ---
try:
    from .nodes import TiledUpscale
    _register("TiledUpscale", TiledUpscale, "Element Tiled Upscale")
except Exception:
    logging.warning("[Element TileEdit] TiledUpscale failed to load:\n%s", traceback.format_exc())

# --- 拆分版节点 ---
try:
    from .nodes_split import ElementTileSplit
    _register("ElementTileSplit", ElementTileSplit, "Element Tile Split")
except Exception:
    logging.warning("[Element TileEdit] ElementTileSplit failed to load:\n%s", traceback.format_exc())

try:
    from .nodes_split import ElementTileInfo
    _register("ElementTileInfo", ElementTileInfo, "Element Tile Info")
except Exception:
    logging.warning("[Element TileEdit] ElementTileInfo failed to load:\n%s", traceback.format_exc())

try:
    from .nodes_encode import ElementTileEncode
    _register("ElementTileEncode", ElementTileEncode, "Element Tile Encode")
except Exception:
    logging.warning("[Element TileEdit] ElementTileEncode failed to load:\n%s", traceback.format_exc())

try:
    from .nodes_merge import ElementTileMerge
    _register("ElementTileMerge", ElementTileMerge, "Element Tile Merge")
except Exception:
    logging.warning("[Element TileEdit] ElementTileMerge failed to load:\n%s", traceback.format_exc())

try:
    from .nodes_patch import ElementKrea2InContextPatch
    _register("ElementKrea2InContextPatch", ElementKrea2InContextPatch, "Element Krea2 In-Context Patch")
except Exception:
    logging.warning("[Element TileEdit] ElementKrea2InContextPatch failed to load:\n%s", traceback.format_exc())
    
try:
    from .nodes_patch import ElementStrengthSchedule
    _register("ElementStrengthSchedule", ElementStrengthSchedule, "Element Strength Schedule")
except Exception:
    logging.warning("[Element TileEdit] ElementStrengthSchedule failed to load:\n%s", traceback.format_exc())

# --- 检测路由（YOLO / SAM3.1 自动识别 bbox） ---
try:
    from .detect import register_routes as _ets_register_routes
    _ets_register_routes()
except Exception:
    logging.warning("[Element TileEdit] detection routes failed to register:\n%s", traceback.format_exc())

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
