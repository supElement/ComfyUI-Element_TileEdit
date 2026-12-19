"""YOLO / SAM3.1 object detection backend for Element Tile Split (by Manual mode).

- YOLO series: any ultralytics `.pt` model under
  `models/yolo`, `models/ultralytics/bbox`, `models/ultralytics/segm`
  (e.g. `face_yolov8n.pt`). Fast, returns bbox per detection.
- SAM3.1: native ComfyUI checkpoints (default folder `models/checkpoints`,
  e.g. `sam3.1_multiplex_fp16.safetensors`). Text-prompted open-vocabulary
  detection; more precise, returns bbox per detection.

Both detectors return boxes in source-image pixel coordinates:
    {"x": float, "y": float, "w": float, "h": float, "score": float, "label": str}

Also registers PromptServer routes used by the node UI:
    GET  /element_tile_edit/models        -> available model files for both backends
    GET  /element_tile_edit/yolo_classes  -> class list ({id, name}) of a YOLO model file
    POST /element_tile_edit/detect        -> run detection on a saved image file
"""

import asyncio
import json
import logging
import os
import re
import struct
import threading
import time
import traceback
from collections import OrderedDict

import numpy as np
import torch
from PIL import Image, ImageOps

import folder_paths

# ---------------------------------------------------------------- model listing

YOLO_SUBDIRS = ("yolo", "ultralytics/bbox", "ultralytics/segm")
_YOLO_GROUP_LABEL = {
    "yolo": "yolo",
    "ultralytics/bbox": "ultralytics/bbox",
    "ultralytics/segm": "ultralytics/segm",
}
_SAM_EXTS = (".safetensors", ".pt", ".pth", ".ckpt")
# Native ComfyUI SAM3 / SAM3.1 state_dict keys (see comfy/model_detection.py)
_SAM3_TRUNK_KEY = "detector.backbone.vision_backbone.trunk.blocks.0.attn.qkv.weight"
_SAM3_QUERY_KEY = "detector.transformer.decoder.query_embed.weight"

_models_cache = {"t": 0.0, "data": None}
_MODELS_CACHE_TTL = 5.0


def _models_dir():
    return folder_paths.models_dir


def _safetensors_keys(path):
    """仅读取 safetensors 头部的 key 列表（不加载权重）。"""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n <= 0 or n > 256 * 1024 * 1024:
            return None
        hdr = json.loads(f.read(n))
    if not isinstance(hdr, dict):
        return None
    return set(hdr.keys()) - {"__metadata__"}


def _looks_like_native_sam3(path):
    """True: 原生 ComfyUI 可加载的 SAM3/SAM3.1 checkpoint；False: 确定不是；None: 无法判断。"""
    low = path.lower()
    if low.endswith(".safetensors"):
        try:
            keys = _safetensors_keys(path)
        except Exception:
            return False
        if not keys:
            return False
        return (_SAM3_TRUNK_KEY in keys) and (_SAM3_QUERY_KEY in keys)
    # 非 safetensors（.pt/.pth/.ckpt）无法廉价校验，只按文件名判定
    return None


def list_models(force=False):
    """扫描磁盘上可用的 YOLO / SAM3.1 模型文件。"""
    now = time.time()
    if not force and _models_cache["data"] is not None and (now - _models_cache["t"]) < _MODELS_CACHE_TTL:
        return _models_cache["data"]

    root = os.path.abspath(_models_dir())
    yolo = []
    for sub in YOLO_SUBDIRS:
        d = os.path.join(root, *sub.split("/"))
        if not os.path.isdir(d):
            continue
        try:
            names = sorted(os.listdir(d), key=str.lower)
        except Exception:
            continue
        for fn in names:
            if not fn.lower().endswith(".pt"):
                continue
            if not os.path.isfile(os.path.join(d, fn)):
                continue
            yolo.append({
                "value": f"{sub}/{fn}",
                "label": fn,
                "group": _YOLO_GROUP_LABEL.get(sub, sub),
            })

    sam3 = []
    seen = set()
    # SAM3.1 默认位置：ComfyUI/models/checkpoints（ComfyUI 原生放置位置）
    scan_dirs = (
        ("checkpoints", os.path.join(root, "checkpoints"), True),
        ("SAM3", os.path.join(root, "SAM3"), False),
    )
    for prefix, d, filter_name in scan_dirs:
        if not os.path.isdir(d):
            continue
        try:
            names = sorted(os.listdir(d), key=str.lower)
        except Exception:
            continue
        for fn in names:
            if filter_name and "sam3" not in fn.lower():
                continue
            if not fn.lower().endswith(_SAM_EXTS):
                continue
            full = os.path.join(d, fn)
            if not os.path.isfile(full):
                continue
            if _looks_like_native_sam3(full) is False:
                continue
            val = f"{prefix}/{fn}"
            if val in seen:
                continue
            seen.add(val)
            sam3.append({"value": val, "label": fn, "group": "sam3.1"})

    data = {"yolo": yolo, "sam3": sam3}
    _models_cache["t"] = now
    _models_cache["data"] = data
    return data


def _in_models_root(path):
    root = os.path.abspath(_models_dir())
    ap = os.path.abspath(path)
    try:
        return os.path.commonpath([root, ap]) == root
    except Exception:
        return False


def resolve_yolo_model(name):
    name = str(name or "").strip()
    if not name:
        raise ValueError("no YOLO model selected")
    root = os.path.abspath(_models_dir())
    cand = None
    if os.path.isabs(name):
        cand = os.path.abspath(name)
    else:
        n = name.replace("\\", "/").lstrip("/")
        cand = os.path.abspath(os.path.join(root, *n.split("/")))
        if not os.path.isfile(cand) and "/" not in n:
            for sub in YOLO_SUBDIRS:
                p = os.path.abspath(os.path.join(root, *sub.split("/"), n))
                if os.path.isfile(p):
                    cand = p
                    break
    if not cand or not os.path.isfile(cand):
        raise FileNotFoundError(f"YOLO model not found: {name}")
    if not _in_models_root(cand):
        raise ValueError(f"YOLO model must be inside models directory: {name}")
    return cand


def resolve_sam_model(name):
    name = str(name or "").strip()
    if not name:
        raise ValueError("no SAM3.1 model selected")
    root = os.path.abspath(_models_dir())
    cand = None
    if os.path.isabs(name):
        cand = os.path.abspath(name)
    else:
        n = name.replace("\\", "/").lstrip("/")
        cand = os.path.abspath(os.path.join(root, *n.split("/")))
        if not os.path.isfile(cand) and "/" not in n:
            for sub in ("checkpoints", "SAM3", "SAM3/sam3", "sam3", "sam3/sam3"):
                p = os.path.abspath(os.path.join(root, *sub.split("/"), n))
                if os.path.isfile(p):
                    cand = p
                    break
    if not cand or not os.path.isfile(cand):
        raise FileNotFoundError(f"SAM3.1 model not found: {name}")
    if not _in_models_root(cand):
        raise ValueError(f"SAM3.1 model must be inside models directory: {name}")
    return cand


# ---------------------------------------------------------------- caches

_YOLO_CACHE = OrderedDict()
_SAM_CACHE = OrderedDict()
_YOLO_CACHE_LIMIT = 3
_SAM_CACHE_LIMIT = 1
_DETECT_LOCK = threading.RLock()


def clear_caches():
    with _DETECT_LOCK:
        _YOLO_CACHE.clear()
        _SAM_CACHE.clear()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _get_yolo(path):
    ent = _YOLO_CACHE.get(path)
    if ent is not None:
        _YOLO_CACHE.move_to_end(path)
        return ent
    from ultralytics import YOLO
    model = YOLO(path)
    _YOLO_CACHE[path] = model
    while len(_YOLO_CACHE) > _YOLO_CACHE_LIMIT:
        _YOLO_CACHE.popitem(last=False)
    return model


def _normalize_names(names):
    """YOLO model.names ({0: 'face'} 或 ['face']) -> [{'id': 0, 'name': 'face'}, ...]"""
    out = []
    if isinstance(names, dict):
        for k, v in names.items():
            try:
                cid = int(k)
            except Exception:
                continue
            out.append({"id": cid, "name": str(v)})
    elif isinstance(names, (list, tuple)):
        out = [{"id": i, "name": str(v)} for i, v in enumerate(names)]
    out.sort(key=lambda c: c["id"])
    return out


_YOLO_CLASSES_CACHE = {}


def _read_yolo_names_from_ckpt(path):
    """不加载完整模型，仅从 .pt checkpoint 里读出 names（类别表）。失败返回 None。"""
    ckpt = None
    try:
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except TypeError:
            ckpt = torch.load(path, map_location="cpu")
        except Exception:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        logging.debug("[TileSplit] torch.load names failed (%s): %s", os.path.basename(path), e)
        return None
    try:
        if isinstance(ckpt, dict):
            for key in ("ema", "model"):
                m = ckpt.get(key)
                nm = getattr(m, "names", None)
                if nm:
                    return nm
            nm = ckpt.get("names")
            if nm:
                return nm
        nm = getattr(ckpt, "names", None)
        if nm:
            return nm
    except Exception as e:
        logging.debug("[TileSplit] read names failed (%s): %s", os.path.basename(path), e)
    return None


def yolo_model_classes(model_name):
    """返回某个 YOLO 模型的类别表 [{'id': 0, 'name': 'face'}, ...]（带缓存）。"""
    path = resolve_yolo_model(model_name)
    if path in _YOLO_CLASSES_CACHE:
        return _YOLO_CLASSES_CACHE[path]
    names = None
    ent = _YOLO_CACHE.get(path)
    if ent is not None:
        names = getattr(ent, "names", None)
    if not names:
        names = _read_yolo_names_from_ckpt(path)
    if not names:
        # 兜底：用 ultralytics 正常加载一次读取 names
        try:
            m = _get_yolo(path)
            names = getattr(m, "names", None)
        except Exception as e:
            logging.warning("[TileSplit] cannot read classes of %s: %s", os.path.basename(path), e)
            names = None
    cls = _normalize_names(names)
    _YOLO_CLASSES_CACHE[path] = cls
    return cls


def _get_sam(path):
    ent = _SAM_CACHE.get(path)
    if ent is not None:
        _SAM_CACHE.move_to_end(path)
        return ent
    import comfy.sd
    out = comfy.sd.load_checkpoint_guess_config(
        path, output_vae=False, output_clip=True, output_model=True)
    if not out or out[0] is None or out[1] is None:
        raise RuntimeError(f"Checkpoint is not a loadable SAM3/SAM3.1 model: {os.path.basename(path)}")
    model, clip = out[0], out[1]
    dif = getattr(getattr(model, "model", None), "diffusion_model", None)
    if dif is None or dif.__class__.__name__ != "SAM3Model":
        raise RuntimeError(f"Checkpoint is not a SAM3/SAM3.1 model: {os.path.basename(path)}")
    while len(_SAM_CACHE) >= _SAM_CACHE_LIMIT:
        _SAM_CACHE.popitem(last=False)
    _SAM_CACHE[path] = (model, clip)
    return model, clip


# ---------------------------------------------------------------- helpers

def _clean_box(x1, y1, x2, y2, W, H, score, label):
    x1 = max(0.0, min(float(W), float(x1)))
    y1 = max(0.0, min(float(H), float(y1)))
    x2 = max(0.0, min(float(W), float(x2)))
    y2 = max(0.0, min(float(H), float(y2)))
    if x2 - x1 < 1.0 or y2 - y1 < 1.0:
        return None
    return {
        "x": round(x1, 2), "y": round(y1, 2),
        "w": round(x2 - x1, 2), "h": round(y2 - y1, 2),
        "score": round(float(score), 4), "label": str(label),
    }


def tensor_to_pil(image_tensor):
    """ComfyUI IMAGE tensor [B,H,W,C] (0..1) 的第一帧 -> PIL RGB。"""
    t = image_tensor[0] if image_tensor.ndim == 4 else image_tensor
    arr = (t.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return Image.fromarray(arr[..., :3], mode="RGB")


def _parse_class_filter(prompt):
    toks = [t.strip().lower() for t in str(prompt or "").split(",") if t.strip()]
    return toks


# ---------------------------------------------------------------- YOLO

def detect_yolo(pil_image, model_name, conf=0.25, iou=0.45, prompt="", max_det=100, info=None):
    path = resolve_yolo_model(model_name)
    W, H = pil_image.size
    try:
        conf = float(conf)
    except Exception:
        conf = 0.25
    conf = max(0.01, min(1.0, conf))
    filters = _parse_class_filter(prompt)
    device = 0 if torch.cuda.is_available() else "cpu"
    with _DETECT_LOCK:
        model = _get_yolo(path)
        try:
            res = model.predict(source=pil_image, conf=conf, iou=float(iou),
                                verbose=False, device=device, max_det=int(max_det or 100))
        except torch.cuda.OutOfMemoryError as e:
            _YOLO_CACHE.pop(path, None)
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            raise RuntimeError(f"YOLO CUDA out of memory: {e}")
        if not res:
            return []
        r = res[0]
        names = getattr(model, "names", {}) or getattr(r, "names", {}) or {}
        if info is not None:
            try:
                info["classes"] = _normalize_names(names)
            except Exception:
                info["classes"] = []
            info["filter_applied"] = bool(filters)
        boxes = []
        if getattr(r, "boxes", None) is None:
            if info is not None:
                info["raw_count"] = 0
            return []
        xyxy = r.boxes.xyxy
        confs = r.boxes.conf
        clss = r.boxes.cls
        if info is not None:
            try:
                info["raw_count"] = int(len(xyxy))
            except Exception:
                pass
        for i in range(len(xyxy)):
            cid = int(clss[i]) if clss is not None else 0
            if isinstance(names, dict):
                label = str(names.get(cid, cid))
            else:
                try:
                    label = str(names[cid])
                except Exception:
                    label = str(cid)
            if filters:
                ll = label.lower()
                if not any(t == ll or t == str(cid) or t in ll for t in filters):
                    continue
            x1, y1, x2, y2 = [float(v) for v in xyxy[i].tolist()]
            b = _clean_box(x1, y1, x2, y2, W, H, float(confs[i]) if confs is not None else 0.0, label)
            if b:
                boxes.append(b)
        boxes.sort(key=lambda b: b["score"], reverse=True)
        return boxes


# ---------------------------------------------------------------- SAM3.1

def _prompt_parts(prompt_text):
    text = str(prompt_text or "").replace("(", "").replace(")", "").strip()
    return [p.strip() for p in text.split(",") if p.strip()]


def build_sam3_prompt(prompt_text, max_det=8):
    """把用户输入规范成 SAM3 tokenizer 的 'cat:N, dog:M' 形式，并返回类别标签列表。"""
    parts = _prompt_parts(prompt_text)
    try:
        default_n = max(1, int(max_det or 8))
    except Exception:
        default_n = 8
    out, labels = [], []
    for p in parts:
        m = re.match(r"^(.+?)\s*:\s*([\d.]+)\s*$", p)
        if m:
            txt = m.group(1).strip()
            n = max(1, round(float(m.group(2))))
            labels.append(txt)
            out.append(txt if n == 1 else f"{txt}:{n}")
        else:
            labels.append(p)
            out.append(p if default_n == 1 else f"{p}:{default_n}")
    return ", ".join(out), labels


def _extract_text_entries(cond, device, dtype, labels):
    meta = {}
    try:
        if len(cond[0]) > 1 and isinstance(cond[0][1], dict):
            meta = cond[0][1]
    except Exception:
        meta = {}
    multi = meta.get("sam3_multi_cond") if meta else None
    entries = []
    if multi:
        for i, e in enumerate(multi):
            emb = e["cond"].to(device=device, dtype=dtype)
            am = e.get("attention_mask")
            am = am.to(device) if am is not None else torch.ones(
                emb.shape[0], emb.shape[1], dtype=torch.int64, device=device)
            label = labels[i] if i < len(labels) else (labels[-1] if labels else "")
            entries.append((emb, am.to(torch.int64) if am.dtype != torch.int64 else am,
                            int(e.get("max_detections", 1) or 1), label))
    else:
        emb = cond[0][0].to(device=device, dtype=dtype)
        am = meta.get("attention_mask") if meta else None
        am = am.to(device) if am is not None else torch.ones(
            emb.shape[0], emb.shape[1], dtype=torch.int64, device=device)
        entries.append((emb, am.to(torch.int64) if am.dtype != torch.int64 else am,
                        1, labels[0] if labels else ""))
    return entries


def detect_sam3(pil_image, model_name, prompt_text, threshold=0.5, max_det=8, limit=64):
    import comfy.model_management as mm
    import comfy.utils

    prompt_str, labels = build_sam3_prompt(prompt_text, max_det=max_det)
    if not prompt_str:
        raise ValueError("SAM3.1 needs a text prompt, e.g. 'face' or 'person'")
    path = resolve_sam_model(model_name)
    try:
        threshold = float(threshold)
    except Exception:
        threshold = 0.5
    threshold = max(0.0, min(1.0, threshold))

    pil = pil_image.convert("RGB")
    W, H = pil.size
    arr = torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).unsqueeze(0)

    with _DETECT_LOCK:
        model, clip = _get_sam(path)
        mm.load_model_gpu(model)
        device = mm.get_torch_device()
        dtype = model.model.get_dtype()
        sam3 = model.model.diffusion_model

        tokens = clip.tokenize(prompt_str)
        cond = clip.encode_from_tokens_scheduled(tokens)
        entries = _extract_text_entries(cond, device, dtype, labels)

        frame = comfy.utils.common_upscale(
            arr[..., :3].movedim(-1, 1), 1008, 1008, "bilinear", "disabled"
        ).to(device=device, dtype=dtype)

        boxes = []
        try:
            with torch.inference_mode():
                for emb, am, md, label in entries:
                    res = sam3(frame, text_embeddings=emb, text_mask=am, boxes=None,
                               threshold=threshold, orig_size=(H, W))
                    pb = res["boxes"][0]
                    sc = res["scores"][0]
                    probs = sc.sigmoid()
                    keep = probs > threshold
                    pb_k = pb[keep].float().cpu()
                    pr_k = probs[keep].float().cpu()
                    if pb_k.numel() == 0:
                        continue
                    order = pr_k.argsort(descending=True)
                    if md and md > 0:
                        order = order[:md]
                    pb_k = pb_k[order]
                    pr_k = pr_k[order]
                    for box, score in zip(pb_k, pr_k):
                        x1, y1, x2, y2 = [float(v) for v in box.tolist()]
                        b = _clean_box(x1, y1, x2, y2, W, H, float(score), label)
                        if b:
                            boxes.append(b)
        except torch.cuda.OutOfMemoryError as e:
            _SAM_CACHE.pop(path, None)
            try:
                mm.soft_empty_cache()
            except Exception:
                pass
            raise RuntimeError(f"SAM3.1 CUDA out of memory: {e}")

        boxes.sort(key=lambda b: b["score"], reverse=True)
        return boxes[:max(1, int(limit or 64))]


# ---------------------------------------------------------------- dispatcher

def detect_from_pil(pil_image, mode, model, prompt="", conf=None, max_det=8, iou=0.45, info=None):
    t0 = time.time()
    mode = str(mode or "").strip().lower()
    if info is None:
        info = {}
    if mode == "yolo":
        c = 0.25 if conf is None else conf
        boxes = detect_yolo(pil_image, model, conf=c, iou=iou, prompt=prompt, info=info)
        label = "YOLO"
    elif mode in ("sam3", "sam3.1", "sam"):
        c = 0.5 if conf is None else conf
        boxes = detect_sam3(pil_image, model, prompt, threshold=c, max_det=max_det)
        label = "SAM3.1"
        info.setdefault("classes", [])
        info.setdefault("raw_count", len(boxes))
        info.setdefault("filter_applied", False)
    else:
        raise ValueError(f"unknown detection mode: {mode}")
    return {
        "boxes": boxes,
        "image_size": [int(pil_image.width), int(pil_image.height)],
        "elapsed": round(time.time() - t0, 2),
        "mode": mode,
        "detector": label,
        # 模型自身的类别表（YOLO）与过滤前原始检出数，供前端提示“过滤不匹配”
        "classes": info.get("classes") or [],
        "raw_count": int(info.get("raw_count", len(boxes)) or 0),
        "filter_applied": bool(info.get("filter_applied")),
    }


def detect_from_tensor(image_tensor, mode, model, prompt="", conf=None, max_det=8, info=None):
    pil = tensor_to_pil(image_tensor)
    return detect_from_pil(pil, mode, model, prompt=prompt, conf=conf, max_det=max_det, info=info)


# ---------------------------------------------------------------- HTTP routes

def _load_image_ref(ref):
    if not isinstance(ref, dict):
        raise ValueError("missing image reference")
    name = str(ref.get("filename") or "").strip()
    if not name:
        raise ValueError("image filename is empty")
    sub = str(ref.get("subfolder") or "").strip().strip("/\\")
    typ = str(ref.get("type") or "input").strip().lower()
    if typ == "input":
        path = folder_paths.get_annotated_filepath(f"{sub}/{name}" if sub else name)
    elif typ == "temp":
        path = os.path.join(folder_paths.get_temp_directory(), sub, name)
    else:
        path = os.path.join(folder_paths.get_output_directory(), sub, name)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"image file not found: {name}")
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def _detect_from_request(body):
    body = body if isinstance(body, dict) else {}
    image = _load_image_ref(body.get("image") or body.get("source"))
    mode = body.get("mode")
    model = body.get("model")
    prompt = body.get("prompt") or ""
    conf = body.get("conf")
    if conf is not None:
        try:
            conf = float(conf)
        except Exception:
            conf = None
    max_det = body.get("max_det", 8)
    try:
        max_det = int(max_det)
    except Exception:
        max_det = 8
    return detect_from_pil(image, mode, model, prompt=prompt, conf=conf, max_det=max_det, info={})


_ROUTES_REGISTERED = False


def register_routes():
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED:
        return
    from aiohttp import web
    from server import PromptServer

    routes = PromptServer.instance.routes

    @routes.get("/element_tile_edit/models")
    async def _ets_models(request):
        try:
            data = await asyncio.to_thread(list_models, True)
        except Exception as e:
            logging.warning("[TileSplit] list models failed: %s", traceback.format_exc())
            return web.json_response({"error": str(e)}, status=500)
        return web.json_response(data)

    @routes.get("/element_tile_edit/yolo_classes")
    async def _ets_yolo_classes(request):
        model = request.query.get("model", "") if hasattr(request, "query") else ""
        try:
            cls = await asyncio.to_thread(yolo_model_classes, model)
        except Exception as e:
            logging.warning("[TileSplit] yolo classes failed: %s", traceback.format_exc())
            return web.json_response({"error": str(e)}, status=500)
        return web.json_response({"model": model, "classes": cls})

    @routes.post("/element_tile_edit/detect")
    async def _ets_detect(request):
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "invalid JSON body"}, status=400)
        try:
            res = await asyncio.to_thread(_detect_from_request, body)
        except Exception as e:
            logging.warning("[TileSplit] detect request failed: %s", traceback.format_exc())
            return web.json_response({"error": str(e)}, status=500)
        return web.json_response(res)

    _ROUTES_REGISTERED = True
    logging.info("[Element TileEdit] detection routes registered")