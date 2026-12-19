"""Convert ultralytics YOLO `.pt` checkpoints to `.safetensors` for Element Tile Edit.

Why:
    `.pt` checkpoints pickle the whole model object (arbitrary code execution risk).
    `.safetensors` stores only plain tensors, so Element Tile Edit loads YOLO models
    from `.safetensors` by rebuilding the network from the architecture YAML that is
    embedded in the safetensors metadata (no pickle).

What is written (same folder as the source `.pt`, same file stem):
    <name>.safetensors
      - tensors  : model.state_dict() (original dtype kept, e.g. float16 / float32)
      - metadata : format = ets_yolo_safetensors_v1
                   yaml / names / nc / task / scale / dtype / sppf_act / kpt_shape /
                   overrides / source / ultralytics

Usage (ComfyUI's embedded Python):
    python tools/convert_yolo_to_safetensors.py
        -> converts everything under <ComfyUI>/models/yolo and <ComfyUI>/models/ultralytics

    python tools/convert_yolo_to_safetensors.py <file.pt | folder> [...]
        -> convert specific files / folders (folders are scanned recursively)

Options:
    --overwrite   re-convert even if a .safetensors already exists
    --delete-pt   delete the source .pt after a successful conversion
    --dry-run     only list what would be converted
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import yaml

FORMAT = "ets_yolo_safetensors_v1"
_REPO_ROOT = Path(__file__).resolve().parent.parent


class UnsupportedArchitecture(RuntimeError):
    """The legacy checkpoint's module structure differs too much from what current ultralytics builds."""


def _default_model_dirs():
    """<ComfyUI>/models/yolo and <ComfyUI>/models/ultralytics (repo is custom_nodes/<name>)."""
    comfy_root = _REPO_ROOT.parent.parent
    models = comfy_root / "models"
    return [p for p in (models / "yolo", models / "ultralytics") if p.is_dir()]


def _sppf_act(model):
    """旧版 YOLOv8 的 SPPF.cv1 带 SiLU，新版 ultralytics 建出来是 Identity。

    这个差异不在 state_dict 里；不记录的话重建出来的网络结构会变，检测框会偏移。
    """
    import torch.nn as nn

    for mod in model.modules():
        if mod.__class__.__name__ == "SPPF" and hasattr(mod, "cv1"):
            act = getattr(mod.cv1, "act", None)
            if isinstance(act, nn.SiLU):
                return "silu"
            if isinstance(act, nn.Identity):
                return "identity"
    return ""


def _validate_rebuild(cfg, meta, tensors):
    """Rebuild the network from metadata exactly like detect.py does, then check that
    every tensor key/shape fits (strict=True). Legacy checkpoints whose module tree can
    no longer be built by the installed ultralytics (e.g. very early YOLOv8 heads)
    cannot be represented as safetensors and must stay .pt."""
    from ultralytics import YOLO

    cfg2 = dict(cfg)
    cfg2.pop("yaml_file", None)
    scale = str(cfg2.get("scale") or meta.get("scale") or "n") or "n"
    d = tempfile.mkdtemp(prefix="ets_cvt_")
    try:
        yp = os.path.join(d, f"yolov8{scale}.yaml")
        with open(yp, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg2, f, allow_unicode=True)
        fresh = YOLO(yp).model
    finally:
        shutil.rmtree(d, ignore_errors=True)
    if meta.get("sppf_act") == "silu":
        import torch.nn as nn
        for mod in fresh.modules():
            if mod.__class__.__name__ == "SPPF" and hasattr(mod, "cv1"):
                mod.cv1.act = nn.SiLU(inplace=True)
    if meta.get("kpt_shape"):
        try:
            fresh.kpt_shape = [int(v) for v in json.loads(meta["kpt_shape"])]
        except Exception:
            pass
    try:
        fresh.load_state_dict(tensors, strict=True)
    except Exception as e:
        lines = [l.strip() for l in str(e).splitlines() if l.strip()]
        detail = lines[1] if len(lines) > 1 else (lines[0] if lines else "")
        raise UnsupportedArchitecture(detail[:180])


def convert_one(pt_path, out_path=None, overwrite=False):
    """Convert one .pt to .safetensors. Returns (out_path, meta, n_tensors)."""
    import torch
    import ultralytics
    from safetensors.torch import save_file
    from ultralytics import YOLO

    pt_path = os.path.abspath(pt_path)
    if out_path is None:
        out_path = os.path.splitext(pt_path)[0] + ".safetensors"
    if not overwrite and os.path.isfile(out_path):
        return out_path, None, 0

    yolo = YOLO(pt_path)
    model = yolo.model

    raw_names = getattr(model, "names", None) or getattr(yolo, "names", None) or {}
    if isinstance(raw_names, dict):
        names = {str(int(k)): str(v) for k, v in raw_names.items()}
    else:
        names = {str(i): str(v) for i, v in enumerate(raw_names)}

    cfg = dict(getattr(model, "yaml", {}) or {})
    cfg.pop("yaml_file", None)

    tensors = {}
    dtype = None
    for k, v in model.state_dict().items():
        if not isinstance(v, torch.Tensor):
            continue
        if dtype is None:
            dtype = v.dtype
        # clone() 保证每个 tensor 有独立 storage（safetensors 不接受共享 storage）
        tensors[k] = v.detach().to("cpu").clone().contiguous()

    meta = {
        "format": FORMAT,
        "task": str(getattr(yolo, "task", None) or getattr(model, "task", "detect") or "detect"),
        "names": json.dumps(names, ensure_ascii=False),
        "nc": str(int(getattr(model, "nc", len(names)) or len(names))),
        "yaml": json.dumps(cfg, ensure_ascii=False),
        "scale": str(cfg.get("scale") or "n"),
        "dtype": str(dtype or "").replace("torch.", ""),
        "sppf_act": _sppf_act(model),
        "ultralytics": str(getattr(ultralytics, "__version__", "")),
        "source": os.path.basename(pt_path),
    }
    kpt_shape = getattr(model, "kpt_shape", None)
    if kpt_shape is not None:
        try:
            meta["kpt_shape"] = json.dumps([int(v) for v in kpt_shape])
        except Exception:
            pass

    ov = {}
    for k, v in (getattr(yolo, "overrides", {}) or {}).items():
        if k in ("model", "cfg", "data"):
            continue
        if isinstance(v, (str, int, float, bool)) or v is None:
            ov[k] = v
    if ov:
        meta["overrides"] = json.dumps(ov, ensure_ascii=False)

    # 自检：用元数据 + 当前 ultralytics 重建网络必须能严格加载全部权重，否则不写文件（保留 .pt）
    _validate_rebuild(cfg, meta, tensors)

    tmp = out_path + ".part"
    try:
        save_file(tensors, tmp, metadata=meta)
        if os.path.isfile(out_path):
            os.remove(out_path)
        os.replace(tmp, out_path)
    finally:
        if os.path.isfile(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass
    return out_path, meta, len(tensors)


def _collect(paths):
    files = []
    for p in paths:
        p = Path(p)
        if p.is_file():
            if p.suffix.lower() == ".pt":
                files.append(p.resolve())
        elif p.is_dir():
            for f in sorted(p.rglob("*.pt")):
                if f.is_file():
                    files.append(f.resolve())
    # de-dup, keep order
    seen, out = set(), []
    for f in files:
        k = str(f).lower()
        if k not in seen:
            seen.add(k)
            out.append(f)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Convert ultralytics YOLO .pt models to .safetensors (Element Tile Edit format)")
    ap.add_argument("paths", nargs="*", help=".pt files or folders (default: <ComfyUI>/models/yolo and models/ultralytics)")
    ap.add_argument("--overwrite", action="store_true", help="re-convert even if .safetensors exists")
    ap.add_argument("--delete-pt", action="store_true", help="delete source .pt after successful conversion")
    ap.add_argument("--dry-run", action="store_true", help="only list the files that would be converted")
    args = ap.parse_args(argv)

    paths = args.paths or [str(p) for p in _default_model_dirs()]
    files = _collect(paths)
    if not files:
        print("No .pt files found in:", ", ".join(str(p) for p in paths) or "(none)")
        return 1

    print(f"Found {len(files)} .pt file(s)")
    ok = skipped = failed = unsupported = 0
    t_all = time.time()
    for i, pt in enumerate(files, 1):
        out = pt.with_suffix(".safetensors")
        if not args.overwrite and out.is_file():
            skipped += 1
            print(f"[{i}/{len(files)}] skip   {pt.name} (.safetensors exists)", flush=True)
            continue
        if args.dry_run:
            print(f"[{i}/{len(files)}] would  {pt} -> {out.name}", flush=True)
            ok += 1
            continue
        t0 = time.time()
        try:
            outp, meta, n = convert_one(str(pt), str(out), overwrite=True)
            mb = os.path.getsize(outp) / (1024 * 1024)
            print(f"[{i}/{len(files)}] ok     {pt.name} -> {os.path.basename(outp)} | {mb:.1f} MB | {n} tensors | "
                  f"task={meta.get('task')} dtype={meta.get('dtype')} sppf={meta.get('sppf_act') or '-'} | "
                  f"{time.time() - t0:.1f}s", flush=True)
            if args.delete_pt:
                try:
                    os.remove(pt)
                except Exception as e:
                    print(f"          warning: could not delete {pt.name}: {e}", flush=True)
            ok += 1
        except UnsupportedArchitecture as e:
            unsupported += 1
            failed += 1
            print(f"[{i}/{len(files)}] skip   {pt.name} (legacy architecture, keep the .pt): {e}", flush=True)
        except Exception as e:
            failed += 1
            print(f"[{i}/{len(files)}] FAILED {pt} -> {type(e).__name__}: {e}", flush=True)

    print(f"Done in {time.time() - t_all:.1f}s: converted={ok} skipped={skipped} "
          f"unsupported={unsupported} failed={failed - unsupported}")
    return 0 if failed - unsupported == 0 else 1


if __name__ == "__main__":
    sys.exit(main())