// tile_split_ui.js — ElementTileSplit 交互面板
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js"; 
import { eeMarkForward } from "./ee_canvas_utils.js";
import { eeRunIsolatedPromptCore, eeAddWindowListener, isNodes2_0, hideWidgetAndSlot } from "./ee_node_utils.js";

const STYLE_ID = "ets-style";
const MIN_DIVS = 2;
/* ================================================================
   Gap 规划 v4（与后端逐位镜像）
   ================================================================ */
const GAP_MAX_ASPECT = 3.0;
const GAP_MIN_SHORT_DIVS = 2;
const GAP_COVER_STEPS = [0, 8, 16, 25];
const GAP_TARGET_TILES = 8;
const GAP_SEARCH_BUDGET = 1200;

const PREVIEW_MAX_EDGE = 2048; 
const HIT = 8; // 显示空间命中容差（crop 式）

/* ============ 倒角行为开关 ============ */
const CORNER_RADIUS_SCALES_WITH_UPSCALE = true;  // true: 半径随 unified_upscale 缩放；false: 固定源像素
const CORNER_INDEPENDENT = true;                 // true: 四角独立；false: 拖一角联锁四角
const CORNER_HANDLE_HIT = 8;                     // 角柄命中半径（显示像素）
const CORNER_MIN_HANDLE_PX = 4;                  // r=0 时手柄最小视觉偏移

const ETS_UPSTREAM = new Set();
const PALETTE = [
  "#ff4d4d", "#ff9a3d", "#ffd93d", "#b8e63d", "#4ade80", "#2dd4bf", "#38bdf8", "#5b8cff",
  "#8b5cf6", "#d946ef", "#f43f8e", "#c2410c", "#166534", "#0e7490", "#1d4ed8", "#6d28d9",
  "#a16207", "#be123c", "#334155", "#7c2d12",
];
const CUR = { n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize", ne: "nesw-resize", sw: "nesw-resize", nw: "nwse-resize", se: "nwse-resize" };
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const snap = (v, d) => Math.round(v / d) * d;
const snapCeil = (v, d) => Math.max(d, Math.ceil(v / d - 1e-6) * d);
const roundDiv = (v, d) => Math.max(d, Math.round(v / d) * d);
function djb2(s) { let h = 5381; for (let i = 0; i < s.length; i++) h = ((h << 5) + h + s.charCodeAt(i)) | 0; return (h >>> 0).toString(36); }

function roundRectPath(ctx, x, y, w, h, rtl, rtr, rbl, rbr) {
  const m = Math.min(w, h) / 2;
  rtl = Math.min(Math.max(0, rtl), m);
  rtr = Math.min(Math.max(0, rtr), m);
  rbl = Math.min(Math.max(0, rbl), m);
  rbr = Math.min(Math.max(0, rbr), m);
  ctx.beginPath();
  ctx.moveTo(x + rtl, y);
  ctx.lineTo(x + w - rtr, y);
  if (rtr > 0) ctx.arcTo(x + w, y, x + w, y + rtr, rtr); else ctx.lineTo(x + w, y);
  ctx.lineTo(x + w, y + h - rbr);
  if (rbr > 0) ctx.arcTo(x + w, y + h, x + w - rbr, y + h, rbr); else ctx.lineTo(x + w, y + h);
  ctx.lineTo(x + rbl, y + h);
  if (rbl > 0) ctx.arcTo(x, y + h, x, y + h - rbl, rbl); else ctx.lineTo(x, y + h);
  ctx.lineTo(x, y + rtl);
  if (rtl > 0) ctx.arcTo(x, y, x + rtl, y, rtl); else ctx.lineTo(x, y);
  ctx.closePath();
}
function hexA(hex, a) {
  const h = String(hex).replace("#", "");
  const n = parseInt(h.length === 3 ? h.split("").map(c => c + c).join("") : h, 16) || 0;
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}
function defaultState() {
  return {
    version: 1, mode: "manual", div: 16,
    unified: { upscale: 2.0, columns: 2, rows: 2, tile_size: 1024 },
    overlap_mode: "px", overlap_px: 64, overlap_pct: 15,
    enable_mask: false, edge_mask_pct: 90, edge_mask_feather: 50,
    fill_gaps: true, gap_max_px: 1536,
    //global_prompt: "enhance quality preserving all the details", 
	//global_prompt: "Enhance image clarity and resolution. Sharpen fine details and textures across the entire image. Add natural micro-detail and micro-contrast. Make edges crisp but clean, surfaces and materials more defined, and reduce blur and noise. Natural colors, realistic light and shadow, professional finish.", 
	global_prompt: "Enhance natural details and textures throughout the image, reduce blur and noise, and improve resolution for a professional-grade result. Maintain consistent hue, lighting, and brightness.", 
    global_append: true, 
    global_negative: "",
	enable_layer_upscale: false,
    source: null, src_w: 0, src_h: 0,
    detect_mode: "yolo", detect_yolo_model: "", detect_sam_model: "",
    detect_prompt: "", detect_filter: "", detect_yolo_conf: 0.25, detect_sam_conf: 0.5, detect_max: 8,
    detect_lock: true,
    layers: [], selected: null, prompt_tab: "global",
  };
}

/* ---------- 与后端逐位一致的几何镜像 ---------- */
function overlapPx(mode, pxVal, pctVal, edge) {
  if (mode === "pct") return Math.round(Math.max(0, Number(pctVal) || 0) / 100 * edge);
  return Math.max(0, Math.round(Number(pxVal) || 0));
}
function splitRegion(x, y, w, h, cols, rows, ov) {
  cols = Math.max(1, cols | 0); rows = Math.max(1, rows | 0); ov = Math.max(0, ov | 0);
  if (cols === 1 && rows === 1) return [{ x, y, w, h, col: 0, row: 0 }];
  const axis = (total, n, o) => {
    if (n === 1) return [[0, total]];
    o = Math.min(o, total);  // 与后端一致：极端 overlap 下保持 step >= 0
    const cw = Math.max(1, Math.floor((total + o * (n - 1)) / n + 0.5));
    const step = (total - cw) / (n - 1);
    const out = [];
    for (let i = 0; i < n; i++) {
      const a = Math.floor(i * step + 0.5);
      const end = i < n - 1 ? a + cw : total;
      out.push([a, end - a]);
    }
    return out;
  };
  const xs = axis(w, cols, ov), ys = axis(h, rows, ov);
  const out = [];
  ys.forEach(([ty, th], j) => xs.forEach(([tx, tw], i) =>
    out.push({ x: x + tx, y: y + ty, w: tw, h: th, col: i, row: j })));
  return out;
}

function balancedSubsplit(rects, gapMax) {
  const out = [];
  for (const { x: rx, y: ry, w: rw, h: rh } of rects) {
    if (rw <= gapMax && rh <= gapMax) { out.push({ x: rx, y: ry, w: rw, h: rh }); continue; }
    const maxSc = Math.max(1, Math.ceil(rw / gapMax)), maxSr = Math.max(1, Math.ceil(rh / gapMax));
    let best = null;
    for (let sc = 1; sc <= maxSc; sc++) {
      const sw = Math.ceil(rw / sc); if (sw > gapMax) continue;
      for (let sr = 1; sr <= maxSr; sr++) {
        const sh = Math.ceil(rh / sr); if (sh > gapMax) continue;
        const a = Math.max(sw, sh) / Math.max(1, Math.min(sw, sh));
        if (!best || a < best[0]) best = [a, sc, sr];
      }
    }
    const [, sc, sr] = best || [0, maxSc, maxSr];
    const sw = Math.ceil(rw / sc), sh = Math.ceil(rh / sr);
    for (let i = 0; i < sc; i++) {
      const x0 = rx + Math.round(i * rw / sc);
      const x1 = rx + Math.round((i + 1) * rw / sc);
      for (let j = 0; j < sr; j++) {
        const y0 = ry + Math.round(j * rh / sr);
        const y1 = ry + Math.round((j + 1) * rh / sr);
        out.push({ x: x0, y: y0, w: x1 - x0, h: y1 - y0 });
      }
    }
  }
  return out;
}


// A 的实际形状（圆角矩形）是否与矩形 rect=[x,y,w,h] 有正面积交集（精确版）
function rectIntersectsRoundedRect(rect, R) {
  const [rx, ry, rw, rh] = rect;
  const rx2 = rx + rw, ry2 = ry + rh;
  
  // 1. 包围盒快速排除
  if (rx2 <= R.x || rx >= R.x + R.w || ry2 <= R.y || ry >= R.y + R.h) return false;
  
  const rtl = R.rtl || 0, rtr = R.rtr || 0, rbl = R.rbl || 0, rbr = R.rbr || 0;
  
  // 2. 判断 rect 是否与 R 的“中心十字区域”相交
  const cx0 = R.x + Math.max(rtl, rbl);
  const cx1 = R.x + R.w - Math.max(rtr, rbr);
  const cy0 = R.y + Math.max(rtl, rtr);
  const cy1 = R.y + R.h - Math.max(rbl, rbr);
  
  if (rx < cx1 && rx2 > cx0 && ry < cy1 && ry2 > cy0) return true;
  
  // 3. 判断 rect 是否与四个圆角（四分之一圆盘）相交
  const circleIntersects = (cx, cy, r) => {
      const nx = Math.max(rx, Math.min(cx, rx2));
      const ny = Math.max(ry, Math.min(cy, ry2));
      return (nx - cx) ** 2 + (ny - cy) ** 2 < r * r; // 严格小于，允许相切
  };

  if (rtl > 0) {
      const cx = R.x + rtl, cy = R.y + rtl;
      const nx = Math.max(rx, Math.min(cx, rx2));
      const ny = Math.max(ry, Math.min(cy, ry2));
      if (nx <= cx && ny <= cy && circleIntersects(cx, cy, rtl)) return true;
  }
  if (rtr > 0) {
      const cx = R.x + R.w - rtr, cy = R.y + rtr;
      const nx = Math.max(rx, Math.min(cx, rx2));
      const ny = Math.max(ry, Math.min(cy, ry2));
      if (nx >= cx && ny <= cy && circleIntersects(cx, cy, rtr)) return true;
  }
  if (rbl > 0) {
      const cx = R.x + rbl, cy = R.y + R.h - rbl;
      const nx = Math.max(rx, Math.min(cx, rx2));
      const ny = Math.max(ry, Math.min(cy, ry2));
      if (nx <= cx && ny >= cy && circleIntersects(cx, cy, rbl)) return true;
  }
  if (rbr > 0) {
      const cx = R.x + R.w - rbr, cy = R.y + R.h - rbr;
      const nx = Math.max(rx, Math.min(cx, rx2));
      const ny = Math.max(ry, Math.min(cy, ry2));
      if (nx >= cx && ny >= cy && circleIntersects(cx, cy, rbr)) return true;
  }
  return false;
}

/* 安全探测扩张：返回在 dir 方向上最多能扩张的安全距离（不碰到任何 A） */
function getSafeExpand(rect, dir, maxDist, regions) {
    const [x, y, w, h] = rect;
    let safe = 0;
    const step = 4; // 先以 4 像素步长快速探测
    while (safe < maxDist) {
        let d = Math.min(maxDist - safe, step);
        let testRect;
        if (dir === 'top') testRect = [x, y - safe - d, w, d];
        else if (dir === 'bottom') testRect = [x, y + h + safe, w, d];
        else if (dir === 'left') testRect = [x - safe - d, y, d, h];
        else if (dir === 'right') testRect = [x + w + safe, y, d, h];
        
        let hit = false;
        for (const rg of regions) {
            if (rectIntersectsRoundedRect(testRect, rg)) { hit = true; break; }
        }
        if (hit) {
            if (d > 1) {
                d = 1;
                if (dir === 'top') testRect = [x, y - safe - 1, w, 1];
                else if (dir === 'bottom') testRect = [x, y + h + safe, w, 1];
                else if (dir === 'left') testRect = [x - safe - 1, y, 1, h];
                else if (dir === 'right') testRect = [x + w + safe, y, 1, h];
                
                let hit1 = false;
                for (const rg of regions) {
                    if (rectIntersectsRoundedRect(testRect, rg)) { hit1 = true; break; }
                }
                if (hit1) break;
                safe += 1;
                continue;
            }
            break;
        }
        safe += d;
    }
    return safe;
}


/* ---------- 新增：圆弧求交与单刀精确切割 ---------- */
function getTopY(lx, R) {
  const rx = R.x, ry = R.y, rw = R.w, rh = R.h;
  const rtl = R.rtl || 0, rtr = R.rtr || 0;
  if (lx < rx) return ry;
  if (lx > rx + rw) return ry;
  if (lx < rx + rtl) {
    const cx = rx + rtl, cy = ry + rtl;
    const dx = cx - lx;
    return cy - Math.sqrt(Math.max(0, rtl * rtl - dx * dx));
  }
  if (lx > rx + rw - rtr) {
    const cx = rx + rw - rtr, cy = ry + rtr;
    const dx = lx - cx;
    return cy - Math.sqrt(Math.max(0, rtr * rtr - dx * dx));
  }
  return ry;
}
function getBottomY(lx, R) {
  const rx = R.x, ry = R.y, rw = R.w, rh = R.h;
  const rbl = R.rbl || 0, rbr = R.rbr || 0;
  if (lx < rx) return ry + rh;
  if (lx > rx + rw) return ry + rh;
  if (lx < rx + rbl) {
    const cx = rx + rbl, cy = ry + rh - rbl;
    const dx = cx - lx;
    return cy + Math.sqrt(Math.max(0, rbl * rbl - dx * dx));
  }
  if (lx > rx + rw - rbr) {
    const cx = rx + rw - rbr, cy = ry + rh - rbr;
    const dx = lx - cx;
    return cy + Math.sqrt(Math.max(0, rbr * rbr - dx * dx));
  }
  return ry + rh;
}
function getLeftX(ly, R) {
  const rx = R.x, ry = R.y, rw = R.w, rh = R.h;
  const rtl = R.rtl || 0, rbl = R.rbl || 0;
  if (ly < ry) return rx;
  if (ly > ry + rh) return rx;
  if (ly < ry + rtl) {
    const cx = rx + rtl, cy = ry + rtl;
    const dy = cy - ly;
    return cx - Math.sqrt(Math.max(0, rtl * rtl - dy * dy));
  }
  if (ly > ry + rh - rbl) {
    const cx = rx + rbl, cy = ry + rh - rbl;
    const dy = ly - cy;
    return cx - Math.sqrt(Math.max(0, rbl * rbl - dy * dy));
  }
  return rx;
}
function getRightX(ly, R) {
  const rx = R.x, ry = R.y, rw = R.w, rh = R.h;
  const rtr = R.rtr || 0, rbr = R.rbr || 0;
  if (ly < ry) return rx + rw;
  if (ly > ry + rh) return rx + rw;
  if (ly < ry + rtr) {
    const cx = rx + rw - rtr, cy = ry + rtr;
    const dy = cy - ly;
    return cx + Math.sqrt(Math.max(0, rtr * rtr - dy * dy));
  }
  if (ly > ry + rh - rbr) {
    const cx = rx + rw - rbr, cy = ry + rh - rbr;
    const dy = ly - cy;
    return cx + Math.sqrt(Math.max(0, rbr * rbr - dy * dy));
  }
  return rx + rw;
}

function subtractSingleCut(p, R) {
  const [px, py, pw, ph] = p;
  const pb = py + ph, pr = px + pw;

  const ox = Math.max(px, R.x);
  const oy = Math.max(py, R.y);
  const ox2 = Math.min(pr, R.x + R.w);
  const oy2 = Math.min(pb, R.y + R.h);
  if (ox >= ox2 || oy >= oy2) return p; // 无交集

  const rtl = R.rtl || 0, rtr = R.rtr || 0, rbl = R.rbl || 0, rbr = R.rbr || 0;
  const _inside = (x, y) => {
    if (x < R.x - 1e-6 || x > R.x + R.w + 1e-6) return false;
    if (y < R.y - 1e-6 || y > R.y + R.h + 1e-6) return false;
    if (rtl > 0 && x < R.x + rtl && y < R.y + rtl) return (x-(R.x+rtl))**2 + (y-(R.y+rtl))**2 <= rtl*rtl + 1e-4;
    if (rtr > 0 && x > R.x + R.w - rtr && y < R.y + rtr) return (x-(R.x+R.w-rtr))**2 + (y-(R.y+rtr))**2 <= rtr*rtr + 1e-4;
    if (rbl > 0 && x < R.x + rbl && y > R.y + R.h - rbl) return (x-(R.x+rbl))**2 + (y-(R.y+R.h-rbl))**2 <= rbl*rbl + 1e-4;
    if (rbr > 0 && x > R.x + R.w - rbr && y > R.y + R.h - rbr) return (x-(R.x+R.w-rbr))**2 + (y-(R.y+R.h-rbr))**2 <= rbr*rbr + 1e-4;
    return true;
  };

  // 完全包含：A 是凸的圆角矩形，矩形 B 四角均在 A 内 ⇔ B ⊆ A
  if (_inside(px, py) && _inside(pr, py) && _inside(px, pb) && _inside(pr, pb)) return null;

  const covTop = (R.x <= px && R.x + R.w >= pr && R.y <= py && R.y + R.h > py) && _inside(px, py) && _inside(pr, py);
  const covBottom = (R.x <= px && R.x + R.w >= pr && R.y < pb && R.y + R.h >= pb) && _inside(px, pb) && _inside(pr, pb);
  const covLeft = (R.y <= py && R.y + R.h >= pb && R.x <= px && R.x + R.w > px) && _inside(px, py) && _inside(px, pb);
  const covRight = (R.y <= py && R.y + R.h >= pb && R.x < pr && R.x + R.w >= pr) && _inside(pr, py) && _inside(pr, pb);

  if (!covTop && !covBottom && !covLeft && !covRight) return p;

  let bestArea = Infinity;
  let bestType = null;
  let bestCut = 0;

  // 修正极值：切入 A 的内部，确保倒角外侧没有未覆盖的空洞
  if (covTop) { // 保留下方，切在上方最深处
    let cutY = Math.min(getBottomY(px, R), getBottomY(pr, R)); 
    cutY = Math.max(py, Math.min(pb, cutY));
    let area = pw * (pb - cutY);
    if (area >= 0 && area < bestArea) { bestArea = area; bestType = 'top'; bestCut = cutY; }
  }
  if (covBottom) { // 保留上方，切在下方最深处
    let cutY = Math.max(getTopY(px, R), getTopY(pr, R)); 
    cutY = Math.max(py, Math.min(pb, cutY));
    let area = pw * (cutY - py);
    if (area >= 0 && area < bestArea) { bestArea = area; bestType = 'bottom'; bestCut = cutY; }
  }
  if (covLeft) { // 保留右侧，切在左侧最深处
    let cutX = Math.min(getRightX(py, R), getRightX(pb, R)); 
    cutX = Math.max(px, Math.min(pr, cutX));
    let area = ph * (pr - cutX);
    if (area >= 0 && area < bestArea) { bestArea = area; bestType = 'left'; bestCut = cutX; }
  }
  if (covRight) { // 保留左侧，切在右侧最深处
    let cutX = Math.max(getLeftX(py, R), getLeftX(pb, R)); 
    cutX = Math.max(px, Math.min(pr, cutX));
    let area = ph * (cutX - px);
    if (area >= 0 && area < bestArea) { bestArea = area; bestType = 'right'; bestCut = cutX; }
  }

  if (bestType === null) return p;

  let nx = px, ny = py, nw = pw, nh = ph;
  if (bestType === 'top') { ny = bestCut; nh = pb - bestCut; }
  else if (bestType === 'bottom') { ny = py; nh = bestCut - py; }
  else if (bestType === 'left') { nx = bestCut; nw = pr - bestCut; }
  else if (bestType === 'right') { nx = px; nw = bestCut - px; }

  if (nw <= 0 || nh <= 0) return null;
  return [nx, ny, nw, nh];
}


function planGaps(covered, div, outW, outH, gapMax, regions = [], targetTiles = GAP_TARGET_TILES) {
  if (!regions.length) return balancedSubsplit([{ x: 0, y: 0, w: outW, h: outH }], gapMax);

  const baseGrid = balancedSubsplit([{ x: 0, y: 0, w: outW, h: outH }], gapMax);

  let pieces = [];
  for (const b of baseGrid) {
    let parts = [[b.x, b.y, b.w, b.h]];
    for (const rg of regions) {
      const nxt = [];
      for (const p of parts) {
        const res = subtractSingleCut(p, rg);
        if (res) nxt.push(res);
      }
      parts = nxt;
      if (!parts.length) break;
    }
    pieces.push(...parts);
  }

  // 【严格遵守】只有相切边宽度完全一致，且贴合的块才允许合并
  const canMerge = (A, B) => {
    const eps = 5.0; // 放宽到 5px 的误差，防止浮点数和取整误差导致漏判
    const [x, y, w, h] = A;
    const [qx, qy, qw, qh] = B;
    
    const vertAlign = Math.abs(x - qx) <= eps && Math.abs(w - qw) <= eps;
    const vertTouch = Math.abs((y + h) - qy) <= eps || Math.abs((qy + qh) - y) <= eps;
    if (vertAlign && vertTouch) return true;

    const horzAlign = Math.abs(y - qy) <= eps && Math.abs(h - qh) <= eps;
    const horzTouch = Math.abs((x + w) - qx) <= eps || Math.abs((qx + qw) - x) <= eps;
    if (horzAlign && horzTouch) return true;
    
    return false;
  };

  let changed = true;
  let iter = 0;
  const maxIter = 60 + pieces.length * 4;
  while (changed && iter < maxIter) {
    changed = false;
    iter++;
    // 碎块优先：最小块先被吸收。若改成大块优先，先合并的大块会把碎块的等长相切边吃掉
    // （例：A 贴右边缘时残留块高度=行高，左列先纵向合成 2 行高的大块后，残留块再也无法合并）
    pieces.sort((a, b) => (a[2] * a[3]) - (b[2] * b[3]));

    for (let i = 0; i < pieces.length; i++) {
      if (!pieces[i]) continue;
      const [x, y, w, h] = pieces[i];

      // ---- 1. 收集所有可合并邻居，挑面积最小的吞（碎块优先消失） ----
      let bestJ = -1, bestArea = Infinity;
      for (let j = 0; j < pieces.length; j++) {
        if (i === j || !pieces[j]) continue;
        if (!canMerge([x, y, w, h], pieces[j])) continue;
        const a = pieces[j][2] * pieces[j][3];
        if (a < bestArea) { bestArea = a; bestJ = j; }
      }

      if (bestJ >= 0) {
        const [qx, qy, qw, qh] = pieces[bestJ];
        const nx = Math.min(x, qx), ny = Math.min(y, qy);
        const nxEnd = Math.max(x + w, qx + qw);
        const nyEnd = Math.max(y + h, qy + qh);
        
        // 直接合并（允许包围盒吃掉 A 的倒角外侧留白）
        pieces[i] = [nx, ny, nxEnd - nx, nyEnd - ny];
        pieces[bestJ] = null;
        changed = true;
        break; 
      }

      // ---- 2. 细长块：向 A 外变胖。画布被背景块铺满，扩张必然会碰到邻居，
      //         因此规则是"相交的邻居必须能被整块吞并"，否则换候选，绝不产生重叠/空洞 ----
      if (Math.max(w, h) / Math.max(1, Math.min(w, h)) > 5.0) {
        let targetW = w, targetH = h;
        if (w > h) targetH = Math.ceil(w / 5.0);
        else       targetW = Math.ceil(h / 5.0);

        const cands = [];
        if (targetH > h) {
          const diff  = targetH - h;
          const safeT = getSafeExpand([x, y, w, h], 'top', Math.min(diff, y), regions);
          const safeB = getSafeExpand([x, y - safeT, w, h + safeT], 'bottom',
                                      Math.min(diff - safeT, outH - (y + h)), regions);
          if (safeT + safeB > 0) cands.push([x, y - safeT, w, h + safeT + safeB]);
          if (safeT > 0) cands.push([x, y - safeT, w, h + safeT]);
          if (safeB > 0) cands.push([x, y, w, h + safeB]);
        } else if (targetW > w) {
          const diff  = targetW - w;
          const safeL = getSafeExpand([x, y, w, h], 'left', Math.min(diff, x), regions);
          const safeR = getSafeExpand([x - safeL, y, w + safeL, h], 'right',
                                      Math.min(diff - safeL, outW - (x + w)), regions);
          if (safeL + safeR > 0) cands.push([x - safeL, y, w + safeL + safeR, h]);
          if (safeL > 0) cands.push([x - safeL, y, w + safeL, h]);
          if (safeR > 0) cands.push([x, y, w + safeR, h]);
        }

        let fattened = false;
        for (const [bx, by, bw, bh] of cands) {
          const swallow = [];
          let ok = true;
          for (let j = 0; j < pieces.length; j++) {
            if (i === j || !pieces[j]) continue;
            const [qx, qy, qw, qh] = pieces[j];
            const ix  = Math.max(bx, qx),      iy  = Math.max(by, qy);
            const ix2 = Math.min(bx + bw, qx + qw), iy2 = Math.min(by + bh, qy + qh);
            if (ix >= ix2 - 0.1 || iy >= iy2 - 0.1) continue;
            if (qx < bx - 0.1 || qy < by - 0.1 ||
                qx + qw > bx + bw + 0.1 || qy + qh > by + bh + 0.1) { ok = false; break; }
            swallow.push(j);
          }
          if (!ok) continue;
          pieces[i] = [bx, by, bw, bh];
          for (const j of swallow) pieces[j] = null;
          changed = true;
          fattened = true;
          break;
        }
        if (fattened) break;
      }
    }
    if (changed) pieces = pieces.filter(p => p !== null);
  }

  let finalPieces = [];
  for (const p of pieces) {
    // 与后端一致：切点可能是圆弧浮点坐标，最终统一取整（Math.round = floor(v+0.5)）
    const pi = [Math.round(p[0]), Math.round(p[1]), Math.round(p[2]), Math.round(p[3])];
    if (pi[2] > gapMax || pi[3] > gapMax) {
      balancedSubsplit([{ x: pi[0], y: pi[1], w: pi[2], h: pi[3] }], gapMax)
        .forEach(sub => finalPieces.push([sub.x, sub.y, sub.w, sub.h]));
    } else {
      finalPieces.push(pi);
    }
  }

  return finalPieces.map(([x, y, w, h]) => ({ x, y, w, h }));
}



/* ---------- 样式 ---------- */
function installStyles() {
  if (document.getElementById(STYLE_ID)) return;
  const st = document.createElement("style");
  st.id = STYLE_ID;
  st.textContent = `
.ets{display:flex;flex-direction:column;width:100%;height:100%;min-height:320px;background:#11141b;color:#e9eef8;border-radius:9px;overflow:hidden;font:12px/1.4 Inter,Segoe UI,Arial,sans-serif;user-select:none;position:relative}
.ets *{box-sizing:border-box}.ets button{font:inherit}
.ets-head{display:flex;align-items:center;gap:6px;padding:6px 8px;background:#1c222d;border-bottom:1px solid #30384a;flex-wrap:wrap;flex-shrink:0}
.ets-run{width:28px;height:24px;border:1px solid #2f7d55;background:#17301f;color:#7cf5b0;border-radius:5px;cursor:pointer;flex-shrink:0}
.ets-run:hover{background:#1f4a2e}
.ets-load{width:32px;border-color:#3b4558;background:#252d3a;color:#dce5f5}
.ets-load:hover{background:#2f3a4c}
.ets-load:disabled{opacity:.35;cursor:not-allowed}
.ets-load:disabled:hover{background:#252d3a}
.ets-tabbtn{padding:3px 10px;border:1px solid #3b4558;background:#252d3a;color:#dce5f5;border-radius:5px;cursor:pointer}
.ets-tabbtn.on{background:#2a4b7a;border-color:#4e7fc0}
.ets-field{display:inline-flex;align-items:center;gap:3px;color:#919bad;white-space:nowrap}
.ets-field input[type=number]{width:44px;height:22px;padding:1px 4px;background:#0d1118;color:#e9eef8;border:1px solid #333d50;border-radius:4px;outline:none}
.ets-field input#ets-ovpx, .ets-field input#ets-utile{width:56px} /* 扩宽特定输入框防止数字显示不全 */
.ets-field input#ets-gmax, .ets-field input#ets-uup { width: 64px; }  /* U-upscale */
.ets-field input#ets-ovpct { width: 42px; }  /* overlap % */
.ets-field input#ets-emaskpct { width: 50px; }  /* edge mask lock % */
.ets-field input#ets-emaskf { width: 50px; }  /* edge mask feather % of lock band */
.ets-field input.ovon{border-color:#43d9d1}

.ets-ov-toggle {
  padding: 0 6px;
  height: 22px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border: 1px solid #3b4558;
  background: #252d3a;
  color: #919bad;
  border-radius: 4px;
  cursor: pointer;
  user-select: none;
  font-size: 11px;
  margin-right: 4px; /* 与输入框拉开一点距离 */
  transition: all 0.2s;
}
.ets-ov-toggle:hover { 
  background: #2f3a4c; 
  color: #dce5f5; 
}
.ets-ov-toggle.ovon { 
  background: #2a4b7a; 
  border-color: #4e7fc0; 
  color: #fff; 
}
.ets-field input[type=checkbox]{accent-color:#43d9d1;width:14px;height:14px}
.ets-status{margin-left:auto;color:#919bad;font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:260px}

.ets .only-count,.ets .only-size,.ets .only-manual{display:none}
.ets.m-count .only-count{display:inline-flex; gap: 12px; align-items: center;}
.ets.m-size .only-size{display:inline-flex}
.ets.m-manual .only-manual{display:inline-flex; gap: 12px; align-items: center; margin-left: 12px;}

.ets-body{display:flex;min-height:0;flex:1}
.ets-canvaswrap{flex:1;min-width:0;display:flex}
.ets-stage{flex:1;display:flex;align-items:center;justify-content:center;position:relative;background:#0d1118;overflow:hidden}
.ets-wrap{position:relative;flex-shrink:0}
.ets-img{display:block;width:100%;height:100%}
.ets-cv{position:absolute;inset:0;width:100%;height:100%;touch-action:none}
.ets-placeholder{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#55627a;text-align:center;padding:0 16px;pointer-events:none;white-space:pre-line}
.ets-side{width:248px;flex-shrink:0;border-left:1px solid #30384a;display:flex;flex-direction:column;background:#141922;min-height:0}
.ets-sidehead{padding:5px 8px;color:#919bad;border-bottom:1px solid #262d3a;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;flex-shrink:0;gap:4px}
.ets-count{font-size:11px;text-align:right;flex:1;min-width:100px;line-height:1.2;word-break:break-all;color:#919bad;}
.ets-list{flex:1;overflow-y:auto;overflow-x:hidden;padding:4px;position:relative;scrollbar-color:#49556a #171c25}
.ets-row{display:flex;align-items:center;gap:6px;padding:4px;border:1px solid #262d3a;border-radius:6px;margin-bottom:4px;background:#191e28;cursor:grab}
.ets-row.sel{border-color:#43d9d1;box-shadow:0 0 0 1px #43d9d155}
.ets-thumb{flex-shrink:0}.ets-thumb canvas{display:block;width:44px;height:33px;border-radius:3px;background:#000}
.ets-badge{width:18px;height:18px;border-radius:4px;display:inline-flex;align-items:center;justify-content:center;color:#111;font-weight:700;flex-shrink:0}
.ets-rowmain{flex:1;min-width:0;display:flex;flex-direction:column;gap:2px}
.ets-rowparams{display:flex;gap:4px;flex-wrap:nowrap;align-items:center;color:#919bad}
.ets-rowparams input{width:32px;height:20px;padding:0 2px;background:#0d1118;color:#e9eef8;border:1px solid #333d50;border-radius:4px;outline:none}
.ets-rowparams input[data-f="upscale"]{width:52px} /* 单独加宽 upscale 输入框 */
.ets-rowparams label{display:inline-flex; align-items:center; gap:4px;}
.ets-del{border:none;background:transparent;color:#ef6a77;cursor:pointer;font-size:13px;padding:2px 4px;flex-shrink:0}
.ets-del:hover{color:#ff9aa5}
.ets-row.gaprow{cursor:default;opacity:.85}
.ets-insert{position:absolute;left:4px;right:4px;height:0;border-top:2px solid #43d9d1;box-shadow:0 0 6px #43d9d1;pointer-events:none;z-index:5}
.ets-prompts{border-top:1px solid #30384a;background:#141922;padding:4px 8px 8px;flex-shrink:0}
.ets-ptabs{display:flex;gap:3px;margin-bottom:4px;align-items:center;flex-wrap:wrap;row-gap:4px}
.ets-ptabs .ets-hint{color:#718096;margin-left:auto}
.ets-dwrap{display:none;width:100%;margin-bottom:4px;align-items:center;gap:4px;flex-wrap:wrap;row-gap:4px;min-width:0}
.ets.m-manual .ets-dwrap{display:flex}
.ets-dwrap select{height:22px;max-width:128px;min-width:56px;padding:0 2px;background:#0d1118;color:#e9eef8;border:1px solid #333d50;border-radius:4px;outline:none;font:inherit}
.ets-dwrap select.ets-dmodel{flex:0 1 128px}
.ets-dwrap input[type=text]{height:22px;width:86px;padding:1px 4px;background:#0d1118;color:#e9eef8;border:1px solid #333d50;border-radius:4px;outline:none;font:inherit}
.ets-dwrap input[type=text].ets-dprompt.sam{width:172px}
.ets-dwrap input.ets-dnum{width:40px;height:22px;padding:1px 2px;background:#0d1118;color:#e9eef8;border:1px solid #333d50;border-radius:4px;outline:none;font:inherit;-moz-appearance:textfield;appearance:textfield}
.ets-dwrap input.ets-dnum::-webkit-outer-spin-button,.ets-dwrap input.ets-dnum::-webkit-inner-spin-button{-webkit-appearance:none;margin:0}
.ets-dwrap label{display:inline-flex;align-items:center;gap:3px;color:#919bad;white-space:nowrap}
.ets-detect{height:22px;padding:0 8px;border:1px solid #2f7d55;background:#17301f;color:#7cf5b0;border-radius:4px;cursor:pointer;white-space:nowrap}
.ets-detect:hover{background:#1f4a2e}
.ets-detect:disabled{opacity:.4;cursor:not-allowed}
.ets-dwrap .ets-detect{margin-left:0}
.ets-dwrap .ets-dclass{font-size:10px;line-height:22px;color:#8fa2c4;min-width:0;max-width:150px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:0 1 auto;}
.ets-dwrap .ets-dlock-wrap{margin-left:auto;display:inline-flex;align-items:center;gap:3px;color:#c3cfe2;white-space:nowrap;cursor:pointer;user-select:none}
.ets-dwrap input[type=checkbox]{accent-color:#43d9d1;width:14px;height:14px;margin:0}
.ets-dwrap .ets-dstate{min-width:58px;text-align:center;padding:0 8px !important;height:22px;background:#2a4b7a !important;border-color:#4e7fc0 !important;color:#fff !important}
.ets-dwrap .ets-dstate:hover{background:#33588c !important}
.ets-ptabs .ets-status{margin-left:4px;max-width:200px;flex:0 1 auto}
.ets textarea{width:100%;resize:none;background:#0d1118;color:#e9eef8;border:1px solid #333d50;border-radius:4px;padding:3px 6px;font:inherit;outline:none}
.ets textarea.ets-p{height:72px;line-height:1.4}.ets textarea.ets-n{height:48px;margin-top:4px;line-height:1.4}
.ets textarea:disabled{opacity:.45}
.ets.inactive { opacity: 0.75; }
.ets input, .ets textarea { user-select: auto; }
body.ets-reordering,body.ets-reordering *{cursor:grabbing !important}
`;
  document.head.appendChild(st);
}

/* ---------- stateWidget 绑定（onNodeCreated 与 onConfigure 共用）---------- */
function bindStateWidget(node, sw) {
  if (!sw) return false;
  sw.serializeValue = () => sw.value;
  const origCb = sw.callback;
  sw.callback = function (v) {
    const rv = origCb?.call(this, v);
    return rv;
  };
  if (node.__ets && node.__ets.stateWidget !== sw) {
    node.__ets.stateWidget = sw;
    node.__ets._suppressLoadOnce = false;
    node.__ets.loadFromState();
    return true;
  }
  return false;
}

/* ---------- 主 UI 类 ---------- */
class TileSplitUI {
  constructor(node, root, stateWidget) {
    this.node = node; this.root = root; this.stateWidget = stateWidget;
    this.state = Object.assign(defaultState(), this.readState());
    this.state.unified = Object.assign(defaultState().unified, this.state.unified || {});
    this.state.edge_mask_feather = clamp(Math.round(this.state.edge_mask_feather) || 0, 0, 100);
    if (!Array.isArray(this.state.layers)) this.state.layers = [];
    this.srcW = this.state.src_w || 0;
    this.srcH = this.state.src_h || 0;
    this.dispScale = 1; this.drag = null; this.previewNewRect = null;
    this.pending = null; this.reorder = null;
    this._unsubs = []; this._suppressLoadOnce = true; this._statusTimer = 0;
    this._imgKind = null; 
	this._previewRef = null;
	this._loadedMeta = null; 
    this._detectPrep = false;
    this._useExistingPreview = false;
    this._runHash = null;
    this._hashSeq = 0;
    this.build(); this.attachEvents(); 
	this.bindImageSource(); this.render();
	this.loadModels();
  }

  /* ===== 持久化（工作流指纹门禁）===== */
  workflowFp() {
    try {
      const g = app.graph;
      const name = g?.extra?.workflow_name || app.workflowManager?.activeWorkflow?.name || "";
      const nodes = (g?.nodes || g?._nodes || []);
      const parts = nodes.map(n => `${n.id}:${n.type}`).sort();
      const links = [];
      const lk = g?.links || {};
      // 新版前端 graph.links 是 Map（或代理），旧版是普通对象：两种都兼容
      let linkList = [];
      try {
        if (typeof lk.values === "function") linkList = Array.from(lk.values());
        else linkList = Object.values(lk);
      } catch (_) { linkList = []; }
      for (const l of linkList) {
        if (l && l.origin_id != null) links.push(`${l.origin_id}>${l.target_id}`);
      }
      links.sort();
      return djb2(name + "#" + parts.join(",") + "#" + links.join(","));
    } catch (_) { return "unknown"; }
  }
  lsKey() { return "ets_state_" + this.node.id; }
  readLocal() {
    try {
      const d = JSON.parse(localStorage.getItem(this.lsKey()) || "null");
      if (!d || d.__v !== 2) return null;                          
      if (String(d.fp) !== String(this.workflowFp())) return null; 
      return d.state || null;
    } catch (_) { return null; }
  }
  readState() {
    const raw = this.stateWidget?.value;
    try { return JSON.parse(typeof raw === "string" ? raw : "{}") || {}; }
    catch (_) { return {}; }
  }
  saveState() {
    if (!this.stateWidget) return;
    this._suppressLoadOnce = true;
    
    const ts = Date.now(); 
    const newVal = JSON.stringify(this.state);
    
    // 只有内容真正改变时才更新 widget 并触发画布变更
    if (this.stateWidget.value !== newVal) {
        this.stateWidget.value = newVal;
        this.stateWidget.callback?.(this.stateWidget.value);
        try { app.graph?.change?.(); } catch (_) {}
        this.node.setDirtyCanvas?.(true, true);
    }
    
    try {
      localStorage.setItem(this.lsKey(), JSON.stringify(
        { __v: 2, fp: this.workflowFp(), ts: ts, state: this.state }));
    } catch (_) {}
  }
  loadFromState() {
    if (this._suppressLoadOnce) { this._suppressLoadOnce = false; return; }
    let st = this.readState();
    const empty = !st || (!st.source && !(st.layers || []).length && !st.src_w);
    if (empty && !this.node.__etsFresh) {
      const cached = this.readLocal();
      if (cached && (cached.source || (cached.layers || []).length || cached.src_w)) st = cached;
    }
    this.state = Object.assign(defaultState(), st);
    this.state.unified = Object.assign(defaultState().unified, st.unified || {});
    this.state.edge_mask_feather = clamp(Math.round(this.state.edge_mask_feather) || 0, 0, 100);
    this.state.layers = (st.layers || []).map((l, i) => Object.assign({
      id: i + 1, color: PALETTE[i % PALETTE.length], x: 0, y: 0, w: 0, h: 0,
      upscale: this.state.unified.upscale, cols: 1, rows: 1, prompt: "", negative: "",
    }, l));
    this.srcW = this.state.src_w || 0;
    this.srcH = this.state.src_h || 0;
    console.debug("[TileSplit] restore:", this.node.id, "src=", this.srcW, "x", this.srcH,
      "layers=", this.state.layers.length, "mode=", this.state.mode, "ref=", !!this.state.preview_ref);
    this.bindImageSource();
    this.render();
  }
  forceReload() { this._suppressLoadOnce = false; this.loadFromState(); }

  /* ===== DOM 构建 ===== */
  build() {
    this.root.className = "ets";
    this.root.innerHTML = `
<div class="ets-head">
  <button class="ets-run" title="仅运行到此节点 | Only run up to this node">▶</button>
  <button class="ets-run ets-load" title="加载本地图像文件 | Load image file">📂</button>
  <button class="ets-tabbtn" data-mode="manual" title="手动绘制框图层 | Manual draw boxes">by Manual</button>
  <button class="ets-tabbtn" data-mode="count" title="按列/行数量分块 | Split by column/row count">by count</button>
  <button class="ets-tabbtn" data-mode="size" title="按分块尺寸分块 | Split by tile size">by size</button>
  
  <label class="ets-field" title="对齐基数（分块尺寸必须是该值的倍数） | Alignment base (tile sizes are multiples of this)">
    Div <input type="number" id="ets-div" min="2" max="256" step="2">
  </label>
  
  <label class="ets-field" title="整体统一放大倍数 | Unified output upscale factor">
    U-upscale <input type="number" id="ets-uup" min="0.1" max="16" step="0.05">
  </label>
  
  <span class="only-count">
    <label class="ets-field" title="列数 | Columns count">
      Cols <input type="number" id="ets-ucols" min="1" max="16" step="1">
    </label>
    <label class="ets-field" title="行数 | Rows count">
      Rows <input type="number" id="ets-urows" min="1" max="16" step="1">
    </label>
  </span>
  
  <span class="only-size">
    <label class="ets-field" title="生成分块的目标尺寸（像素） | Target tile size (pixels)">
      tile <input type="number" id="ets-utile" min="8" max="8192" step="16">
    </label>
  </span>
  
  <span class="ets-field" title="相邻分块的重叠像素 | Overlap pixels between tiles">
    overlap <span class="ets-ov-toggle" data-ov="px">px</span><input type="number" id="ets-ovpx" min="0" step="8">
  </span>
  <span class="ets-field" title="相邻分块的重叠百分比 | Overlap percentage between tiles">
    <span class="ets-ov-toggle" data-ov="pct">%</span><input type="number" id="ets-ovpct" min="0" step="1">
  </span>
  <label class="ets-field" title="开启后 overlap 外圈用 mask 锁住：重采样时该带不参与重绘，只作为参考；Merge 端会自动剔除该带 | Lock the outer overlap band so sampling never repaints it (reference only); Merge drops it automatically">
    edge mask <input type="checkbox" id="ets-emask">
  </label>
  <label class="ets-field" id="ets-emaskpct-wrap" title="锁边带宽 = overlap/2 × 该比例（0–100%） | Locked band = overlap/2 × this percentage (0–100%)">
    lock <input type="number" id="ets-emaskpct" min="0" max="100" step="5">%
  </label>
  <label class="ets-field" id="ets-emaskf-wrap" title="锁定带内部的羽化比例（0–100%，相对该边锁定带宽度）| 羽化只向 mask=0 一侧腐蚀：外沿保持 0，越往块内越接近 1，到锁定带内沿正好到 1；不会侵占带外的可重绘区（0% = 硬边，100% = 整条锁定带都是渐变）| Feather inside the locked band as a percentage of its width (0–100%). The outer edge stays locked and the ramp ends at the band's inner edge, so the repaint area outside the band is never reduced (0% = hard edge, 100% = the whole band is a gradient)">
    feather <input type="number" id="ets-emaskf" min="0" max="100" step="5">%
  </label>
  
  <span class="only-manual">
    <label class="ets-field" title="自动拆分未被手绘框覆盖的区域 | Smart-split uncovered area">
      fill gaps <input type="checkbox" id="ets-fg">
    </label>
    <label class="ets-field" title="补块的最大边长（像素） | Max side length for gap tiles (pixels)">
      max side <input type="number" id="ets-gmax" min="8" max="8192" step="16">
    </label>
  </span>
</div>
<div class="ets-body">
  <div class="ets-canvaswrap"><div class="ets-stage">
    <div class="ets-wrap"><img class="ets-img" draggable="false"><canvas class="ets-cv"></canvas></div>
    <div class="ets-placeholder"></div>
  </div></div>
  <div class="ets-side">
    <div class="ets-sidehead">
      <div style="display:flex; align-items:center; gap:6px;">
        <span>Layers</span>
        <label class="ets-field" title="开启时图层独立放大参数生效 | Enable independent layer upscale" style="font-size:11px; margin-left:4px;">
          <input type="checkbox" id="ets-lup" style="margin:0;"> alone
        </label>
      </div>
      <span class="ets-count"></span>
    </div>
    <div class="ets-list"></div>
  </div>
</div>
<div class="ets-prompts">
  <div class="ets-dwrap">
    <button class="ets-tabbtn ets-dstate" title="点击切换检测模型：YOLO（速度快）/ SAM3.1（文本提示，更精确） | Click to toggle: YOLO (fast) / SAM3.1 (text-prompted, more precise)">yolo</button>
    <select class="ets-dmodel" title="选择检测模型文件 | Select detection model file"></select>
    <input type="text" class="ets-dprompt" spellcheck="false">
    <span class="ets-dclass"></span>
    <label class="ets-dconf-wrap" title="置信度阈值 (0-1) | Confidence threshold (0-1)">conf <input type="number" class="ets-dnum ets-dconf" min="0" max="1" step="0.05"></label>
    <label class="ets-dmax-wrap" title="SAM3.1 每个类别最多检测数量 | SAM3.1 max detections per category">max <input type="number" class="ets-dnum ets-dmax" min="1" max="100" step="1"></label>
    <label class="ets-dlock-wrap" title="force 开：运行工作流时强制用所选模型重新检测，并用新结果替换自动检测框。| force 关：运行工作流时不再强制检测，直接使用画布上现有的框（删除/调整后的结果会被保留）；detect 按钮仍可手动触发检测。 | ON: force re-detection on every workflow run and replace auto boxes. OFF: workflow run uses the current boxes as-is, no forced re-detection (manual detect still works).">
      force <input type="checkbox" class="ets-dlock">
    </label>
    <button class="ets-detect" title="立即检测当前图像中的目标并生成框图层 | Detect objects in the current image now">detect</button>
  </div>
  <div class="ets-ptabs">
    <button class="ets-tabbtn" data-ptab="layer" title="当前选中图层的提示词 | Prompt for the selected layer">layer prompt</button>
    <button class="ets-tabbtn" data-ptab="global" title="应用于所有分块的全局提示词 | Global prompt applied to all tiles">global prompt</button>
	<label class="ets-field" style="margin-left: 8px;" title="开：追加至所有图层提示词后面。关：仅作为没有填写提示词的图层/背景的默认值。 | ON: append to all layer prompts. OFF: only use as default for empty layers.">
      add <input type="checkbox" id="ets-gappend">
    </label>
    <span class="ets-hint"></span>
    <span class="ets-status"></span> 
  </div>
  <textarea class="ets-p" placeholder="positive prompt" title="正向提示词 | Positive prompt"></textarea>
  <textarea class="ets-n" placeholder="negative prompt" title="负向提示词 | Negative prompt"></textarea>
</div>
<input type="file" accept="image/*" style="display:none" class="ets-file">`;
    const q = s => this.root.querySelector(s);
    this.stageEl = q(".ets-stage"); this.wrapEl = q(".ets-wrap");
    this.imgEl = q(".ets-img"); this.cv = q(".ets-cv");
    this.loadBtn = q(".ets-load");
    this.placeholderEl = q(".ets-placeholder"); this.statusEl = q(".ets-status");
    this.listEl = q(".ets-list"); this.countEl = q(".ets-count");
    this.pEl = q("textarea.ets-p"); this.nEl = q("textarea.ets-n");
    this.hintEl = q(".ets-hint"); this.fileEl = q(".ets-file");
    this.dwrapEl = q(".ets-dwrap");
    this.detectBtn = q(".ets-detect");
    this.dstateBtn = q(".ets-dstate");
    this.dmodelSel = q(".ets-dmodel");
    this.dpromptEl = q(".ets-dprompt");
    this.dclassEl = q(".ets-dclass");
    this._clsCache = {};
    this._clsLoading = {};
    this.dconfEl = q(".ets-dconf");
    this.dmaxEl = q(".ets-dmax");
    this.dmaxWrap = q(".ets-dmax-wrap");
    this.dlockEl = q(".ets-dlock");
    this._models = null;
    this._modelsLoading = null;
    this._detecting = false;
    this._pendingDetect = false;
    this._pendingDetectTimer = 0;
    this._doptSig = "";

    eeMarkForward(this.root);
    this.pEl.setAttribute("data-ee-native-scroll", "");
    this.nEl.setAttribute("data-ee-native-scroll", "");

  }
  _isActive() {
    try {
      const sn = app.canvas?.selected_nodes;
      if (sn && this.node.id != null && sn[this.node.id]) return true;
    } catch (_) {}
    return false;
  }
  
  updateScrollZones() {
    this.listEl.removeAttribute("data-ee-native-scroll");
  }

  /* ===== 事件 ===== */
  attachEvents() {
    this.root.querySelectorAll("[data-mode]").forEach(b => b.onclick = () => {
      this.state.mode = b.dataset.mode; this.saveState(); this.render();
    });
    this.root.querySelectorAll("[data-ptab]").forEach(b => b.onclick = () => {
      this.state.prompt_tab = b.dataset.ptab; this.saveState(); this.render();
    });

    // ---- YOLO / SAM3.1 自动检测控件 ----
    this.dstateBtn.onclick = () => {
      this.state.detect_mode = this._detectMode() === "sam3" ? "yolo" : "sam3";
      this.saveState(); this.render();
    };
    this.dmodelSel.addEventListener("change", () => {
      const v = this.dmodelSel.value || "";
      if (this._detectMode() === "sam3") this.state.detect_sam_model = v;
      else this.state.detect_yolo_model = v;
      this.saveState();
      this.syncDetectUI();
      this.status(v ? "detector: " + v.split("/").pop() : "detector off");
      if (this._detectMode() === "yolo" && v) this.loadClasses(v);
    });
    this.dpromptEl.addEventListener("input", () => {
      clearTimeout(this._dptimer);
      this._dptimer = setTimeout(() => {
        if (this._detectMode() === "sam3") this.state.detect_prompt = this.dpromptEl.value;
        else this.state.detect_filter = this.dpromptEl.value;
        this.saveState();
      }, 350);
    });
    this.dconfEl.addEventListener("change", () => {
      let v = parseFloat(this.dconfEl.value);
      if (!isFinite(v)) v = this._detectMode() === "sam3" ? 0.5 : 0.25;
      v = clamp(v, 0, 1);
      if (this._detectMode() === "sam3") this.state.detect_sam_conf = v;
      else this.state.detect_yolo_conf = v;
      this.dconfEl.value = v;
      this.saveState();
    });
    this.dmaxEl.addEventListener("change", () => {
      const v = clamp(Math.round(parseFloat(this.dmaxEl.value)) || 8, 1, 100);
      this.state.detect_max = v;
      this.dmaxEl.value = v;
      this.saveState();
    });
    this.detectBtn.onclick = () => this.runDetect();
    this.dlockEl.addEventListener("change", () => {
      this.state.detect_lock = !!this.dlockEl.checked;
      this.saveState();
      this.status(this.state.detect_lock
        ? "force on: workflow run re-detects every time"
        : "force off: workflow run keeps the current boxes");
    });
	
    const gapp = this.root.querySelector("#ets-gappend");
    gapp.addEventListener("change", () => { 
        this.state.global_append = gapp.checked; 
        this.saveState(); 
        this.render(); 
    });

    const lup = this.root.querySelector("#ets-lup");
    lup.addEventListener("change", () => {
        this.state.enable_layer_upscale = lup.checked; 
        this.saveState(); 
        this.render(); 
    });


    this.root.querySelector(".ets-run").onclick = async () => {
      this.status("queueing isolated run…");
      try { await eeRunIsolatedPromptCore(this.node, "TileSplit"); this.status("queued"); }
      catch (e) { this.status("run failed: " + e.message); }
    };
    this.loadBtn.onclick = () => {
      if (this.inputConnected()) return;
      this.fileEl.click();
    };
    this.stageEl.addEventListener("click", () => {
      if (!this.srcW && !this.inputConnected()) this.fileEl.click();
    });
    const onNum = (id, fn) => {
      const el = this.root.querySelector("#" + id);
      el.addEventListener("change", () => { fn(parseFloat(el.value) || 0); this.saveState(); this.render(); });
    };
    onNum("ets-div", v => { this.state.div = clamp(Math.round(v) || 16, 2, 256); });
    onNum("ets-uup", v => { this.state.unified.upscale = clamp(v || 2, 0.1, 16); });
    onNum("ets-ucols", v => { this.state.unified.columns = clamp(Math.round(v) || 2, 1, 16); });
    onNum("ets-urows", v => { this.state.unified.rows = clamp(Math.round(v) || 2, 1, 16); });
    onNum("ets-utile", v => { this.state.unified.tile_size = clamp(roundDiv(v || 1024, this.state.div), this.state.div, 8192); });
    onNum("ets-gmax", v => { this.state.gap_max_px = clamp(roundDiv(v || 1536, this.state.div), this.state.div, 8192); });
    onNum("ets-ovpx", v => { this.state.overlap_px = Math.max(0, Math.round(v)); });
    onNum("ets-ovpct", v => { this.state.overlap_pct = Math.max(0, v || 0); });
    onNum("ets-emaskpct", v => { this.state.edge_mask_pct = clamp(Math.round(v) || 0, 0, 100); });
    onNum("ets-emaskf", v => { this.state.edge_mask_feather = clamp(Math.round(v) || 0, 0, 100); });

    const emask = this.root.querySelector("#ets-emask");
    emask.addEventListener("change", () => {
      this.state.enable_mask = emask.checked;
      this.saveState();
      this.render();
    });
	
    this.root.querySelectorAll('.ets-ov-toggle').forEach(btn => {
      btn.onclick = () => {
        this.state.overlap_mode = btn.dataset.ov;
        this.saveState(); 
        this.render();
      };
    });
	
	const fg = this.root.querySelector("#ets-fg");
    fg.addEventListener("change", () => { this.state.fill_gaps = fg.checked; this.saveState(); this.render(); });

    this.cv.addEventListener("pointerdown", e => this.onCanvasDown(e));
    this.cv.addEventListener("pointermove", e => this.onCanvasMove(e));
    this.cv.addEventListener("pointerup", e => this.onCanvasUp(e));
    this.cv.addEventListener("pointercancel", () => { this.drag = null; this.previewNewRect = null; this.draw(); });
    this.root.addEventListener("dragover", e => e.preventDefault());
    this.root.addEventListener("drop", e => {
      e.preventDefault();
      if (this.inputConnected()) return;   
      const f = [...(e.dataTransfer?.files || [])].find(f => f.type.startsWith("image/"));
      if (f) this.uploadImage(f);
    });
    this.fileEl.addEventListener("change", e => {
      if (!this.inputConnected() && e.target.files?.[0]) this.uploadImage(e.target.files[0]);
      e.target.value = "";
    });
    this._unsubs.push(eeAddWindowListener("paste", (e) => {
      if (!this._isActive()) return;
      const items = [...(e.clipboardData?.items || [])];
      const imgItem = items.find(it => it.type?.startsWith("image/"));
      if (!imgItem) return;
      e.preventDefault(); e.stopPropagation(); 
      if (this.inputConnected()) return;        
      const f = imgItem.getAsFile();
      if (f) this.uploadImage(f);
    }, true));
    this._unsubs.push(eeAddWindowListener("keydown", (e) => {
      if (e.key !== "Delete" && e.key !== "Backspace") return;
      if (!this._isActive() || this.state.selected == null) return;
      const t = e.target || {};
      const tag = (t.tagName || "").toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select" || t.isContentEditable) return;
      e.preventDefault(); e.stopPropagation();
      this.deleteLayer(this.state.selected);
    }, true));
	
    const onCtrlKey = (down) => (e) => {
      if (e.key !== "Control" && e.key !== "Meta") return;
      if (!this._isActive() || !this._lastDisp) return;
      this.updateHoverCursor(down);
    };
    this._unsubs.push(eeAddWindowListener("keydown", onCtrlKey(true), true));
    this._unsubs.push(eeAddWindowListener("keyup", onCtrlKey(false), true));
	
    const pdeb = fn => { clearTimeout(this._ptimer); this._ptimer = setTimeout(fn, 350); };
    this.pEl.addEventListener("input", () => {
      const t = this.promptTarget();
      if (t) { t.obj[t.pk] = this.pEl.value; if (t.obj.auto) t.obj.auto = false; pdeb(() => this.saveState()); }
    });
    this.nEl.addEventListener("input", () => {
      const t = this.promptTarget();
      if (t) { t.obj[t.nk] = this.nEl.value; if (t.obj.auto) t.obj.auto = false; pdeb(() => this.saveState()); }
    });

    this._ro = new ResizeObserver(() => {
      clearTimeout(this._roT);
      this._roT = setTimeout(() => {
        this.layoutCanvas();
        this.draw();
        this.node.setDirtyCanvas?.(true, true);
      }, 100);
    });
    setTimeout(() => this._ro.observe(this.root), 100);

    // 等待上游出图时若执行报错/被中断：结束等待，避免 detect 一直卡在“…”状态
    this._execErrCb = (ev) => {
      if (!this._pendingDetect) return;
      const d = ev?.detail || {};
      const msg = String(d.exception_message || d.message || "").split("\n")[0].trim();
      this._clearPendingDetect("upstream run failed" + (msg ? ": " + msg : ""));
    };
    // 上游没被改动时整条依赖链都命中缓存：本节点不会再次执行（不会触发 onExecuted），
    // 此时直接把画布上现有预览当作最新结果继续检测，避免 detect 一直等待
    this._cachedCb = (ev) => {
      if (!this._pendingDetect) return;
      const ids = (ev?.detail?.nodes || ev?.detail?.data?.nodes || []).map(String);
      if (!ids.includes(String(this.node.id))) return;
      const ref = this.detectImageRef();
      this._clearPendingDetect();
      if (ref) {
        this._useExistingPreview = true;
        setTimeout(() => { try { this.runDetect(); } catch (_) {} }, 30);
      } else {
        this.status("upstream image is cached but preview is missing — press ▶ once, then detect");
      }
    };
    try {
      api.addEventListener?.("execution_error", this._execErrCb);
      api.addEventListener?.("execution_interrupted", this._execErrCb);
      api.addEventListener?.("execution_cached", this._cachedCb);
    } catch (_) {}
  }
  detachEvents() {
    this._unsubs.forEach(u => { try { u(); } catch (_) {} });
    this._unsubs = [];
    this._ro?.disconnect();
    clearTimeout(this._ptimer); 
	clearTimeout(this._dptimer);
	clearTimeout(this._statusTimer);
	clearTimeout(this._roT);
    clearTimeout(this._pendingDetectTimer);
    this._pendingDetect = false;
    try {
      if (this._execErrCb) {
        api.removeEventListener?.("execution_error", this._execErrCb);
        api.removeEventListener?.("execution_interrupted", this._execErrCb);
      }
      if (this._cachedCb) api.removeEventListener?.("execution_cached", this._cachedCb);
    } catch (_) {}
    this._execErrCb = null;
    this._cachedCb = null;
    this.removeDocDragListeners();
  }

  /* ===== 图像源 ===== */
  imgUrl(info) {
    const q = new URLSearchParams();
    q.set("filename", info?.filename || "");
    q.set("subfolder", info?.subfolder || "");
    q.set("type", info?.type || "input");
    return "/view?" + q.toString();
  }
  
  /* ---- 输入连接解析（兼容新旧版 litegraph：graph.links 可能是 Map 或普通对象；
         slot.link 可能是 link id、link 对象，或用 node.getInputLink(slot) 读取） ---- */
  inputSlotIndex(name = "image") {
    const ins = this.node?.inputs || [];
    let idx = ins.findIndex(x => x && x.name === name);
    if (idx < 0) idx = ins.findIndex(x => x && String(x.type || "").toUpperCase() === "IMAGE");
    return idx;
  }

  _linkById(id) {
    try {
      if (id == null) return null;
      const g = app.graph;
      if (!g) return null;
      if (typeof g.getLink === "function") { const l = g.getLink(id); if (l) return l; }
      const lk = g.links;
      if (!lk) return null;
      if (typeof lk.get === "function") return lk.get(id) || null;
      return lk[id] || null;
    } catch (_) { return null; }
  }

  _linkFromSlot(node, idx) {
    try {
      if (!node || idx == null || idx < 0) return null;
      if (typeof node.getInputLink === "function") {
        try { const l = node.getInputLink(idx); if (l) return l; } catch (_) {}
      }
      const inp = (node.inputs || [])[idx];
      let id = inp && inp.link;
      if (id != null && typeof id === "object") id = id.id ?? null;
      return id != null ? this._linkById(id) : null;
    } catch (_) { return null; }
  }

  _nodeById(id) {
    try {
      const g = app.graph;
      if (!g || id == null) return null;
      if (typeof g.getNodeById === "function") return g.getNodeById(id) || null;
      return (g._nodes || []).find(n => n && n.id === id) || null;
    } catch (_) { return null; }
  }

  // 上游节点若带 image 下拉框（LoadImage / LoadImageOutput 等），直接给出文件引用
  _widgetImageRef(up) {
    try {
      const w = (up?.widgets || []).find(x => x && x.name === "image");
      const v = w && w.value;
      if (Array.isArray(v) && v[0]) return { filename: String(v[0]), subfolder: v[1] || "", type: v[2] || "input" };
      if (typeof v === "string" && v) {
        // "name.png [output]" / "dir/name.png [temp]"：方括号里是目录类型，斜杠前是子目录
        const m = v.match(/^(.*?)\s*\[([^\]]*)\]$/);
        const raw = (m ? m[1] : v).trim();
        let type = m ? String(m[2] || "").trim().toLowerCase() : "input";
        if (type !== "input" && type !== "output" && type !== "temp") type = "input";
        const norm = raw.replace(/\\/g, "/");
        const slash = norm.lastIndexOf("/");
        if (slash >= 0) return { filename: norm.slice(slash + 1), subfolder: norm.slice(0, slash), type };
        return { filename: norm, subfolder: "", type };
      }
    } catch (_) {}
    return null;
  }

  // 透传类节点（不改变像素，只原样转发 IMAGE）：继续向上找可解析的加载器
  _isPassthroughUpstream(up) {
    const t = String(up?.type || up?.constructor?.comfyClass || up?.constructor?.name || "");
    return /^(PreviewImage|SaveImage|PreviewAny|Reroute)$/i.test(t);
  }

  upstreamImageRef() {
    try {
      const link = this.inputLinkObj();
      if (!link) return null;
      let up = this._nodeById(link.origin_id);
      const seen = new Set();
      for (let depth = 0; up && depth < 8; depth++) {
        if (seen.has(up.id)) break;
        seen.add(up.id);
        const ref = this._widgetImageRef(up);
        if (ref) return ref;
        if (!this._isPassthroughUpstream(up)) break;
        const ins = up.inputs || [];
        let nextLink = null;
        for (let i = 0; i < ins.length; i++) {
          const inp = ins[i];
          if (inp && inp.type && String(inp.type).toUpperCase().indexOf("IMAGE") < 0) continue;
          const l = this._linkFromSlot(up, i);
          if (l) { nextLink = l; break; }
        }
        if (!nextLink) break;
        up = this._nodeById(nextLink.origin_id);
      }
    } catch (_) {}
    return null;
  }
  
  setImg(url, kind, meta) {
    const seq = (this._imgSeq = (this._imgSeq || 0) + 1);
    const loader = new Image();
    loader.onload = () => {
      if (seq !== this._imgSeq) return;
      this._imgKind = kind;
      this.imgEl.src = url;
      this._loadedMeta = (meta && meta.w > 0 && meta.h > 0)
        ? { w: meta.w | 0, h: meta.h | 0, url: this.imgEl.src } : null;
    };
    loader.onerror = () => {
      if (seq !== this._imgSeq) return;
      console.warn("[TileSplit] img failed:", (url || "").slice(0, 120));
      this.status("image unavailable (kept last one)");
    };
    loader.src = url;
  }

  inputLinkObj() {
    const idx = this.inputSlotIndex();
    if (idx < 0) return null;
    return this._linkFromSlot(this.node, idx);
  }

  inputConnected() {
    try {
      const idx = this.inputSlotIndex();
      if (idx < 0) return false;
      const node = this.node;
      if (typeof node.isInputConnected === "function") {
        try { if (node.isInputConnected(idx)) return true; } catch (_) {}
      }
      return !!this._linkFromSlot(node, idx);
    } catch (_) {}
    return false;
  }
  // 当前 image 输入连接来源的签名（用于识别“连接对象换了”）
  _upstreamSig() {
    try {
      if (!this.inputConnected()) return "none";
      const l = this.inputLinkObj();
      return l ? `n${l.origin_id}:${l.origin_slot ?? 0}` : "conn";
    } catch (_) { return "?"; }
  }
  // 上游依赖子图签名：包含本节点及所有上游节点的 class_type / 输入（提示词、seed、参数、上游图片名等），
  // 用来判断画布上的预览图是否已经落后于当前上游参数（只比连接签名无法发现“改了采样器提示词/参数”）
  _upstreamPromptHash(prompt) {
    try {
      const selfId = String(this.node.id);
      const selfNode = prompt[selfId];
      if (!selfNode) return "";
      const iso = {};
      const trace = (id) => {
        const n = prompt[id];
        if (!n || iso[id]) return;
        iso[id] = [n.class_type, n.inputs];
        const ins = n.inputs || {};
        for (const k in ins) {
          const v = ins[k];
          if (Array.isArray(v) && v.length === 2) trace(String(v[0]));
        }
      };
      // 只统计上游依赖，不包含本节点自己的输入（layout_data 会随画框/检测变化，与上游出图无关）
      const selfIns = selfNode.inputs || {};
      for (const k in selfIns) {
        const v = selfIns[k];
        if (Array.isArray(v) && v.length === 2) trace(String(v[0]));
      }
      const str = JSON.stringify(iso);
      let h1 = 0x811c9dc5, h2 = 0x9e3779b9;
      for (let i = 0; i < str.length; i++) {
        const c = str.charCodeAt(i);
        h1 = Math.imul(h1 ^ c, 0x01000193);
        h2 = Math.imul(h2 ^ c, 0x85ebca6b);
      }
      return (h1 >>> 0).toString(16).padStart(8, "0") + (h2 >>> 0).toString(16).padStart(8, "0") + ":" + str.length;
    } catch (_) { return ""; }
  }
  async _computeUpstreamHash() {
    try {
      const p = await app.graphToPrompt();
      return this._upstreamPromptHash(p?.output || {});
    } catch (_) { return ""; }
  }
  // 运行结束后异步补记当前预览对应的上游签名（例如用户直接点 ▶ 运行时）
  _capturePreviewHash(pr) {
    const seq = (this._hashSeq = (this._hashSeq || 0) + 1);
    this._computeUpstreamHash().then((h) => {
      if (!h || seq !== this._hashSeq) return;
      const cur = this.state.preview_ref || this._previewRef;
      if (!cur || cur.filename !== pr.filename || (cur.up || "") !== (pr.up || "")) return;
      if (cur.up_hash === h) return;
      cur.up_hash = h;
      this.saveState();
    }).catch(() => {});
  }
  bindImageSource() {
    const connected = this.inputConnected();
    const sig = this._upstreamSig();
    const prevSig = this._boundSig;
    const switched = prevSig !== undefined && prevSig !== sig;
    this._boundSig = sig;
    // 换了图像来源：上一个来源留下的自动检测框不再可信，先清掉
    if (switched) this.dropAutoLayers();
    if (connected) {
      const up = this.upstreamImageRef();
      if (up && up.filename) {
        this.setImg(this.imgUrl(up), "upstream", null);
        return;
      }
      let previewRef = this.state.preview_ref || this._previewRef;
      // preview_ref 记录了产生它的上游连接签名(up)。连接换成别的来源后，旧预览属于旧图
      // （例如之前加载/运行过的图像 A），不能拿来当当前输入图像 B 显示或送去检测
      if (previewRef && previewRef.up && previewRef.up !== sig) previewRef = null;
      if (switched && previewRef && !previewRef.up) previewRef = null;
      if (previewRef === null && this.state.preview_ref) {
        this.state.preview_ref = null;
        this._previewRef = null;
        this.saveState();
      }
      if (previewRef && previewRef.filename) {
        this.setImg(this.imgUrl(previewRef) + "&cb=" + Date.now(), "preview", previewRef);
        return;
      }
      // 上游是采样器/解码器等需要执行才能出图的节点：此时还没有可显示的文件，
      // 清掉可能残留的本地图/旧预览（含尺寸），避免画布显示旧图造成误判
      // （点击 detect / ▶ 会先执行上游再出图）
      const hasShown = !!(this._imgKind || this.srcW || this.srcH || this.state.src_w || this.state.src_h || this.imgEl.getAttribute("src"));
      if (hasShown) this.clearImage(); else this.render();
      return;
    }
    const s = this.state.source;
    if (s && s.filename) {
      this.setImg(this.imgUrl(s), "source", null);
      return;
    }
    this.clearImage();
  }

  clearImage() {
    this._imgSeq = (this._imgSeq || 0) + 1; 
    this._imgKind = null;
    this._loadedMeta = null;
    this._lastDisp = null;
    this._lastCursor = null;
    this._lastHoverId = null;
    this.imgEl.removeAttribute("src");
	this.imgEl.style.display = "none";
    this.cv.style.cursor = "default";
    const had = !!(this.srcW || this.srcH || this.state.src_w || this.state.src_h);
    this.srcW = 0;
    this.srcH = 0;
    this.state.src_w = 0;
    this.state.src_h = 0;
    if (had) this.saveState();
    this.render();
  }
  
  hookUpstreamWidget() {
    try {
      ETS_UPSTREAM.add(this);
      const link = this.inputLinkObj();
      const up = link ? this._nodeById(link.origin_id) : null;
      const w = up?.widgets?.find(x => x.name === "image");
      if (!w || w.__etsUpHooked) return;
      w.__etsUpHooked = true;
      const cb = w.callback;
      w.callback = function (v) {
        const rv = cb?.call(this, v);
        ETS_UPSTREAM.forEach(ui => { try { ui.onUpstreamChanged(); } catch (_) {} });
        return rv;
      };
    } catch (_) {}
  }

  onUpstreamChanged() {
    if (!this.inputConnected()) return;
    const up = this.upstreamImageRef();
    if (!up || !up.filename) return;
    this.dropAutoLayers();
    this.setImg(this.imgUrl(up) + "&t=" + Date.now(), "upstream", null);
    this.status("upstream image changed");
  }

  _handleExecuted(out) {
    out = out || {};
    let changed = false;
    // ComfyUI 会把 ui 每个键的值展开成 list（值为 list 本身则保持）：既兼容后端已包一层 list
    // 的新格式（[obj]），也兼容旧格式/自定义返回（obj）
    const pick = (v) => (Array.isArray(v) ? v[0] : v);
    const srcInfo = pick(out.src);
    const srcW = (srcInfo && typeof srcInfo === "object") ? (srcInfo.w | 0) : 0;
    const srcH = (srcInfo && typeof srcInfo === "object") ? (srcInfo.h | 0) : 0;

    if (srcInfo && typeof srcInfo === "object" && srcW && srcH) {
      if (this.state.src_w !== srcW || this.state.src_h !== srcH) {
        this.state.src_w = srcW;
        this.state.src_h = srcH;
        this.srcW = srcW;
        this.srcH = srcH;
        changed = true;
      }
    }
    
    const ref = pick(out.preview);
    if (ref && typeof ref === "object" && ref.filename) {
      const pr = { 
        filename: ref.filename, 
        subfolder: ref.subfolder || "", 
        type: ref.type || "input", 
        w: ref.w || 0, 
        h: ref.h || 0,
        // 记录产生该预览的输入连接来源：连接换了之后旧预览会被判定为过期
        up: this._upstreamSig(),
      };
      // detect 触发的隔离运行：签名在入队前已经算好，直接同步记下，避免后续自动检测误判过期
      if (this._runHash) {
        pr.up_hash = this._runHash;
        this._runHash = null;
      }
      const cur = this.state.preview_ref;
      if (!cur || 
          cur.filename !== pr.filename || 
          cur.w !== pr.w || 
          cur.h !== pr.h || 
          cur.up !== pr.up) {
        this._previewRef = pr;
        this.state.preview_ref = pr;
        changed = true;
        if (!pr.up_hash) this._capturePreviewHash(pr);
      } else if (pr.up_hash) {
        if (cur.up_hash !== pr.up_hash) { cur.up_hash = pr.up_hash; changed = true; }
      } else if (!cur.up_hash) {
        this._capturePreviewHash(cur);
      } else {
        this._capturePreviewHash(cur);
      }
    }
    
    const bgList = Array.isArray(out.bg_image) ? out.bg_image : (out.bg_image ? [out.bg_image] : []);
    if (bgList.length > 0) {
      const img = bgList[0];
      const url = api.apiURL(`/view?filename=${encodeURIComponent(img.filename)}&type=${img.type}&subfolder=${img.subfolder}&t=${Date.now()}`);
      const w = (img.w || srcW || 0) | 0, h = (img.h || srcH || 0) | 0;
      this.setImg(url, "preview", { w, h });
    } else if (ref && typeof ref === "object" && ref.filename) {
      const w = (ref.w || srcW || 0) | 0, h = (ref.h || srcH || 0) | 0;
      this.setImg(this.imgUrl(ref) + "&t=" + Date.now(), "preview", { w, h });
    }
    
    // 仅在数据真实改变时保存状态
    if (changed) {
      this.saveState();
    }
    this.render();

    // 后端在 workflow 运行时自动检测的结果：替换旧的自动检测图层并显示 bbox 框
    const det = pick(out.detections);
    if (det && typeof det === "object") {
      const detCls = Array.isArray(det.classes) ? det.classes : [];
      if (det.ok && det.mode !== "sam3" && detCls.length && det.model) this._clsCache[det.model] = detCls;
      if (det.ok) {
        const n = this.applyDetections(Array.isArray(det.layers) ? det.layers : [], { sx: 1, sy: 1 });
        let msg = `${det.mode === "sam3" ? "SAM3.1" : "YOLO"}: ${n} box(es) detected` +
          (det.elapsed != null ? ` · ${det.elapsed}s` : "");
        if (det.mode !== "sam3" && n === 0) {
          const zmsg = this._detectZeroMsg(det.prompt || "", detCls, Number(det.raw_count) || 0);
          if (zmsg) msg = zmsg;
        }
        this.status(msg);
        // 后端这次运行已经带着自动检测结果回来了：结束“点击 detect 后等待上游出图”的挂起状态
        if (this._pendingDetect) this._clearPendingDetect();
      } else if (det.error) {
        this.status("auto detect failed: " + det.error);
      }
    }
  }

  async uploadImage(file) {
    if (this.inputConnected()) return;
    this.status("uploading…");
    try {
      const fd = new FormData();
      fd.append("image", file, "ets_" + Date.now() + "_" + (file.name || "paste.png"));
      fd.append("subfolder", "element_tile_split");
      fd.append("type", "input");
      fd.append("overwrite", "0");
      const r = await fetch("/upload/image", { method: "POST", body: fd });
      const d = await r.json();
      if (!d?.name) throw new Error(d?.error || "upload rejected");
      this.state.source = { filename: d.name, subfolder: d.subfolder || "element_tile_split", type: d.type || "input" };
      this.state.src_w = 0; this.state.src_h = 0;
      this._imgKind = "source";
      this._loadedMeta = null;
      this.setImg(this.imgUrl(this.state.source), "source", null);
      this.saveState();
      this.status("loaded " + d.name);
    } catch (err) { this.status("upload failed: " + err.message); }
  }

  layoutCanvas() {
    if (!this.srcW || !this.srcH) return;
    const availW = Math.max(80, this.stageEl.clientWidth - 16);
    const availH = Math.max(60, this.stageEl.clientHeight - 16);
    const ar = this.srcW / this.srcH;
    let w = availW, h = w / ar;
    if (h > availH) { h = availH; w = h * ar; }
    w = Math.floor(w); h = Math.floor(h);
    if (this.wrapEl.style.width === w + "px" && this.wrapEl.style.height === h + "px") return;
    this.wrapEl.style.width = w + "px";
    this.wrapEl.style.height = h + "px";
    const dpr = window.devicePixelRatio || 1;
    this.cv.width = Math.round(w * dpr);
    this.cv.height = Math.round(h * dpr);
    this.dispScale = (this.cv.clientWidth || w) / this.srcW;
  }
  outCanvasSize() {
    const s = this.state;
    return [snapCeil(this.srcW * s.unified.upscale, s.div), snapCeil(this.srcH * s.unified.upscale, s.div)];
  }
  // 真实输出尺寸：后端 Merge 按它裁剪，不受 div 向上取整影响
  outImageSize() {
    const s = this.state;
    return [Math.max(1, Math.round(this.srcW * s.unified.upscale)),
            Math.max(1, Math.round(this.srcH * s.unified.upscale))];
  }
  layerRegionOut(l) {
    const s = this.state, up = s.unified.upscale, div = s.div;
    const [ow, oh] = this.outCanvasSize();
    const rx = clamp(snap(l.x * up, div), 0, ow - div);
    const ry = clamp(snap(l.y * up, div), 0, oh - div);
    const rw = (l.x + l.w >= this.srcW - 0.5) ? (ow - rx) : clamp(snap(l.w * up, div), div, ow - rx);
    const rh = (l.y + l.h >= this.srcH - 0.5) ? (oh - ry) : clamp(snap(l.h * up, div), div, oh - ry);
    
    const scale_r = CORNER_RADIUS_SCALES_WITH_UPSCALE ? up : 1.0;
    const half_lim = Math.max(1, Math.floor(Math.min(rw, rh) / 2));
    const rtl = Math.min(Math.round((l.r_tl || 0) * scale_r), half_lim);
    const rtr = Math.min(Math.round((l.r_tr || 0) * scale_r), half_lim);
    const rbl = Math.min(Math.round((l.r_bl || 0) * scale_r), half_lim);
    const rbr = Math.min(Math.round((l.r_br || 0) * scale_r), half_lim);

    return { x: rx, y: ry, w: rw, h: rh, rtl, rtr, rbl, rbr };
  }
  unifiedTiles() {
    const s = this.state;
    const [ow, oh] = this.outCanvasSize();
    let cols, rows;
    if (s.mode === "size") {
      cols = Math.max(1, Math.ceil(ow / s.unified.tile_size));
      rows = Math.max(1, Math.ceil(oh / s.unified.tile_size));
    } else { cols = s.unified.columns; rows = s.unified.rows; }
    const ov = overlapPx(s.overlap_mode, s.overlap_px, s.overlap_pct, Math.min(ow / cols, oh / rows));
    return splitRegion(0, 0, ow, oh, cols, rows, ov);
  }
  gapRectsOut(regions) {
    const s = this.state, div = s.div;
    const [ow, oh] = this.outCanvasSize();
    if (ow <= 0 || oh <= 0 || div <= 0) return [];
    const cacheKey = JSON.stringify(regions) + `|${div}|${s.gap_max_px}|${ow}|${oh}`;
    if (this._gapCache && this._gapCache.key === cacheKey) return this._gapCache.rects;
    if (this.drag && this._gapCache) return this._gapCache.rects;

    const colsN = Math.floor(ow / div), rowsN = Math.floor(oh / div);
    if (colsN <= 0 || rowsN <= 0) return [];
    const covered = Array.from({ length: rowsN }, () => new Array(colsN).fill(false));
    for (const rg of regions) {
      const c0 = Math.floor(rg.x / div), r0 = Math.floor(rg.y / div);
      const c1 = Math.ceil((rg.x + rg.w) / div), r1 = Math.ceil((rg.y + rg.h) / div);
      for (let r = Math.max(0, r0); r < Math.min(rowsN, r1); r++)
        for (let c = Math.max(0, c0); c < Math.min(colsN, c1); c++) covered[r][c] = true;
    }

    const rects = planGaps(covered, div, ow, oh, s.gap_max_px, regions);
    this._gapCache = { key: cacheKey, rects };
    return rects;
  }
  totalTileCount() {
    const s = this.state;
    if (s.mode !== "manual") return this.unifiedTiles().length;
    let n = 0;
    for (const l of s.layers) n += Math.max(1, l.cols) * Math.max(1, l.rows);
    if (s.fill_gaps) n += this.gapRectsOut(s.layers.map(l => this.layerRegionOut(l))).length;
    return n;
  }
  draw() {
    const ctx = this.cv.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const W = this.cv.width / dpr, H = this.cv.height / dpr;
    ctx.clearRect(0, 0, W, H);
    if (!this.srcW) return;
    const k = this.dispScale || 1;
    const kOut = k / (this.state.unified.upscale || 1);
    const s = this.state;
    ctx.font = "bold 11px Inter, Arial";
    ctx.textBaseline = "middle";
    if (s.mode === "manual") {
      if (s.fill_gaps) {
        const gaps = this.gapRectsOut(s.layers.map(l => this.layerRegionOut(l)));
        ctx.setLineDash([5, 4]);
        ctx.strokeStyle = "#7b8494";
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (const g of gaps) {
          ctx.rect(g.x * kOut, g.y * kOut, g.w * kOut, g.h * kOut);
        }
        ctx.stroke();
        for (const g of gaps) {
          ctx.fillStyle = "rgba(123,132,148,.07)";
          ctx.fillRect(g.x * kOut, g.y * kOut, g.w * kOut, g.h * kOut);
          ctx.fillStyle = "#7b8494";
          ctx.textAlign = "left";
          ctx.fillText("G", g.x * kOut + 5, g.y * kOut + 10);
        }
        ctx.setLineDash([]);
      }
      s.layers.forEach((l, i) => this.drawBox(ctx, l, i, k, l.id === s.selected));
    } else {
      const tiles = this.unifiedTiles();
      ctx.setLineDash([5, 4]);
      for (let i = 0; i < tiles.length; i++) {
        const t = tiles[i];
        ctx.strokeStyle = "#93a7c9"; ctx.lineWidth = 1;
        ctx.strokeRect(t.x * kOut + .5, t.y * kOut + .5, t.w * kOut - 1, t.h * kOut - 1);
        ctx.fillStyle = "#93a7c9"; ctx.textAlign = "left";
        ctx.fillText(String(i + 1), t.x * kOut + 5, t.y * kOut + 10);
      }
      ctx.setLineDash([]);
    }
    if (this.previewNewRect) {
      const d = this.previewNewRect;
      const x = Math.min(d.x0, d.x1) * k, y = Math.min(d.y0, d.y1) * k;
      const w = Math.abs(d.x1 - d.x0) * k, h = Math.abs(d.y1 - d.y0) * k;
      ctx.setLineDash([4, 3]); ctx.strokeStyle = "#43d9d1"; ctx.lineWidth = 1.5;
      ctx.strokeRect(x + .5, y + .5, w, h);
      ctx.setLineDash([]);
    }
    this.refreshStatus();
  }
  drawBox(ctx, l, i, k, sel) {
    const x = l.x * k, y = l.y * k, w = l.w * k, h = l.h * k;
    const rtl = (l.r_tl | 0) * k, rtr = (l.r_tr | 0) * k;
    const rbl = (l.r_bl | 0) * k, rbr = (l.r_br | 0) * k;

    roundRectPath(ctx, x, y, w, h, rtl, rtr, rbl, rbr);
    ctx.fillStyle = hexA(l.color, .12);
    ctx.fill();
    ctx.strokeStyle = l.color;
    ctx.lineWidth = sel ? 2.5 : 1.5;
    ctx.stroke();

    if (sel) {
      // 8 点缩放柄（原样）
      const pts = [[x, y], [x + w / 2, y], [x + w, y], [x, y + h / 2],
                   [x + w, y + h / 2], [x, y + h], [x + w / 2, y + h], [x + w, y + h]];
      for (const [px, py] of pts) {
        ctx.fillStyle = "#fff";
        ctx.fillRect(px - 3.5, py - 3.5, 7, 7);
        ctx.strokeStyle = l.color; ctx.lineWidth = 1.2;
        ctx.strokeRect(px - 3.5, py - 3.5, 7, 7);
      }
      // 4 角倒角柄（圆点）
      const t = (r) => Math.max(r, CORNER_MIN_HANDLE_PX);
      const cpts = [
        [x + t(rtl), y + t(rtl)],
        [x + w - t(rtr), y + t(rtr)],
        [x + t(rbl), y + h - t(rbl)],
        [x + w - t(rbr), y + h - t(rbr)],
      ];
      for (const [px, py] of cpts) {
        ctx.beginPath(); ctx.arc(px, py, 4, 0, Math.PI * 2);
        ctx.fillStyle = "#43d9d1"; ctx.fill();
        ctx.strokeStyle = "#0b1e24"; ctx.lineWidth = 1; ctx.stroke();
      }
    }

    const s = 18, bx = x + 2, by = y + 2;
    ctx.fillStyle = l.color;
    ctx.fillRect(bx, by, s, s);
    ctx.strokeStyle = "rgba(0,0,0,.45)"; ctx.lineWidth = 1;
    ctx.strokeRect(bx + .5, by + .5, s - 1, s - 1);
    ctx.fillStyle = "#111"; ctx.textAlign = "center";
    ctx.fillText(String(i + 1), bx + s / 2, by + s / 2 + .5);
  }

  toDisp(e) {
    const r = this.cv.getBoundingClientRect();
    const cw = this.cv.clientWidth || r.width;
    const ch = this.cv.clientHeight || r.height;
    return [(e.clientX - r.left) * (cw / r.width),
            (e.clientY - r.top) * (ch / r.height)];
  }
  toSrc(e) {
    const k = this.dispScale || 1;
    const [dx, dy] = this.toDisp(e);
    return [dx / k, dy / k];
  }
  boxDisp(l) {
    const k = this.dispScale || 1;
    return { x: l.x * k, y: l.y * k, w: l.w * k, h: l.h * k };
  }
  edgeHit(dp, b) {
    const x2 = b.x + b.w, y2 = b.y + b.h;
    if (dp[0] < b.x - HIT || dp[0] > x2 + HIT || dp[1] < b.y - HIT || dp[1] > y2 + HIT) return null;
    const nL = Math.abs(dp[0] - b.x) <= HIT, nR = Math.abs(dp[0] - x2) <= HIT;
    const nT = Math.abs(dp[1] - b.y) <= HIT, nB = Math.abs(dp[1] - y2) <= HIT;
    if (nT && nL) return "nw";
    if (nT && nR) return "ne";
    if (nB && nL) return "sw";
    if (nB && nR) return "se";
    if (nT) return "n";
    if (nB) return "s";
    if (nL) return "w";
    if (nR) return "e";
    return "move";
  }

  cornerHit(dp, l) {
    const k = this.dispScale || 1;
    const b = this.boxDisp(l);
    const t = (r) => Math.max(r * k, CORNER_MIN_HANDLE_PX);
    const pts = [
      ["tl", b.x + t(l.r_tl), b.y + t(l.r_tl)],
      ["tr", b.x + b.w - t(l.r_tr), b.y + t(l.r_tr)],
      ["bl", b.x + t(l.r_bl), b.y + b.h - t(l.r_bl)],
      ["br", b.x + b.w - t(l.r_br), b.y + b.h - t(l.r_br)],
    ];
    for (const [name, px, py] of pts) {
      if (Math.hypot(dp[0] - px, dp[1] - py) <= CORNER_HANDLE_HIT) return name;
    }
    return null;
  }

  hitAt(dp) {
    for (let i = this.state.layers.length - 1; i >= 0; i--) {
      const l = this.state.layers[i];
      const h = this.edgeHit(dp, this.boxDisp(l));
      if (h) return { handle: h, layer: l };
    }
    return null;
  }
  onCanvasDown(e) {
    if (e.button !== 0 || !this._isActive() || !this.srcW) return;
    if (this.state.mode !== "manual") return;
    const dp = this.toDisp(e);
    const [sx, sy] = this.toSrc(e);
    try { this.cv.setPointerCapture(e.pointerId); } catch (_) {}
    if (e.ctrlKey || e.metaKey) {
      this.drag = { type: "new", x0: sx, y0: sy, x1: sx, y1: sy };
      this._lastCursor = "crosshair";
      this._lastHoverId = null;
      this.cv.style.cursor = "crosshair";
      return;
    }
	
    // 选中层的角柄优先（不影响其它层的移动/缩放）
    const selLayer = this.state.layers.find(x => x.id === this.state.selected);
    if (selLayer) {
      const corner = this.cornerHit(dp, selLayer);
      if (corner) {
        this.drag = { type: "corner", id: selLayer.id, corner };
        this.cv.style.cursor = "crosshair";
        return;
      }
    }
	
    const hit = this.hitAt(dp);
    if (hit) {
      this.selectLayer(hit.layer.id, false);
      if (hit.handle === "move") {
        this.drag = { type: "move", id: hit.layer.id, ox: sx, oy: sy, orig: { x: hit.layer.x, y: hit.layer.y } };
      } else {
        this.drag = { type: "resize", id: hit.layer.id, handle: hit.handle, orig: { ...hit.layer } };
      }
    } else {
      this.drag = null;
      this.selectLayer(null, true);
    }
  }
  
  updateHoverCursor(forceCrosshair = false) {
    if (this.drag) return;
    const s = this.state;
    if (s.mode !== "manual" || !this._isActive() || !this.srcW || !this._lastDisp) return;
	
    const selLayer = s.layers.find(x => x.id === s.selected);
    if (selLayer && this.cornerHit(this._lastDisp, selLayer)) {
      if (this._lastCursor !== "crosshair") {
        this._lastCursor = "crosshair";
        this._lastHoverId = selLayer.id;
        this.cv.style.cursor = "crosshair";
      }
      return;
    }
	
    const hit = forceCrosshair ? null : this.hitAt(this._lastDisp);
    const cur = !hit ? "crosshair" : (hit.handle === "move" ? "move" : CUR[hit.handle]);
    const hoverId = hit?.layer.id ?? null;
    if (this._lastCursor !== cur || this._lastHoverId !== hoverId) {
      this._lastCursor = cur;
      this._lastHoverId = hoverId;
      this.cv.style.cursor = cur;
    }
  }
  
  onCanvasMove(e) {
    const dp = this.toDisp(e);
    const [sx, sy] = this.toSrc(e);
    const d = this.drag, s = this.state, div = s.div, min = div * MIN_DIVS;
    this._lastDisp = dp;                       

    if (!d) {
      this.updateHoverCursor(e.ctrlKey || e.metaKey);
      return;
    }

    if (d.type === "new") {
      if (this._lastCursor !== "crosshair") {
        this._lastCursor = "crosshair";
        this._lastHoverId = null;
        this.cv.style.cursor = "crosshair";
      }
      d.x1 = sx; d.y1 = sy;
      this.previewNewRect = { ...d };
      this.draw();
      return;
    }

    // if (d.type === "new") { d.x1 = sx; d.y1 = sy; this.previewNewRect = { ...d }; this.draw(); return; }
    const l = s.layers.find(x => x.id === d.id);
    if (!l) return;
	
    if (d.type === "corner") {
      const lim = Math.floor(Math.min(l.w, l.h) / 2);
      let r;
      if (d.corner === "tl") r = Math.max(sx - l.x, sy - l.y);
      if (d.corner === "tr") r = Math.max((l.x + l.w) - sx, sy - l.y);
      if (d.corner === "bl") r = Math.max(sx - l.x, (l.y + l.h) - sy);
      if (d.corner === "br") r = Math.max((l.x + l.w) - sx, (l.y + l.h) - sy);
      r = clamp(Math.round(r), 0, lim);
      if (CORNER_INDEPENDENT) {
        l["r_" + d.corner] = r;
      } else {
        l.r_tl = l.r_tr = l.r_bl = l.r_br = r;
      }
      this.draw();
      return;
    }
	
    if (d.type === "move") {
      l.x = clamp(snap(d.orig.x + (sx - d.ox), div), 0, Math.max(0, this.srcW - l.w));
      l.y = clamp(snap(d.orig.y + (sy - d.oy), div), 0, Math.max(0, this.srcH - l.h));
    } else {
      const o = d.orig, h = d.handle;
      let x = o.x, y = o.y, x2 = o.x + o.w, y2 = o.y + o.h;
      if (h.includes("e")) x2 = clamp(snap(sx, div), o.x + min, this.srcW);
      if (h.includes("s")) y2 = clamp(snap(sy, div), o.y + min, this.srcH);
      if (h.includes("w")) x = clamp(snap(sx, div), 0, o.x + o.w - min);
      if (h.includes("n")) y = clamp(snap(sy, div), 0, o.y + o.h - min);
      l.x = x; l.y = y; l.w = x2 - x; l.h = y2 - y;
    }
    this.draw();
  }
  onCanvasUp(e) {
    const d = this.drag;
    this.drag = null; this.previewNewRect = null;
    if (!d) return;
    if (d.type === "new") this.finalizeNew(d);
    else {
      const dl = this.state.layers.find(x => x.id === d.id);
      // 用户手动调整过的自动检测框 → 固定为手绘层，下次检测不再替换
      if (dl && dl.auto) dl.auto = false;
      this.clampLayer(dl);
      this.saveState(); this.render();
    }
    this.updateHoverCursor(!!(e && (e.ctrlKey || e.metaKey)));
  }
  finalizeNew(d) {
    const div = this.state.div, min = div * MIN_DIVS;
    const rx0 = Math.min(d.x0, d.x1), ry0 = Math.min(d.y0, d.y1);
    const rx1 = Math.max(d.x0, d.x1), ry1 = Math.max(d.y0, d.y1);
    if (rx1 - rx0 < div * 0.5 || ry1 - ry0 < div * 0.5) return;
    const x = clamp(snap(rx0, div), 0, Math.max(0, this.srcW - min));
    const y = clamp(snap(ry0, div), 0, Math.max(0, this.srcH - min));
    const w = clamp(snap(rx1 - rx0, div), min, this.srcW - x);
    const h = clamp(snap(ry1 - ry0, div), min, this.srcH - y);
    const layer = {
      id: Date.now() + Math.floor(Math.random() * 1000), color: this.nextColor(),
      x, y, w, h, upscale: this.state.unified.upscale, cols: 1, rows: 1, prompt: "", negative: "",
	  r_tl: 0, r_tr: 0, r_bl: 0, r_br: 0,
    };
    this.state.layers.push(layer);
    this.state.selected = layer.id;
    this.state.prompt_tab = "layer";
    this.saveState(); this.render();
  }
  nextColor() {
    const used = new Set(this.state.layers.map(l => l.color));
    for (const c of PALETTE) if (!used.has(c)) return c;
    return PALETTE[this.state.layers.length % PALETTE.length];
  }
  clampLayer(l) {
    if (!l) return;
    const min = this.state.div * MIN_DIVS;
    l.w = clamp(l.w, min, this.srcW); l.h = clamp(l.h, min, this.srcH);
    l.x = clamp(l.x, 0, this.srcW - l.w); l.y = clamp(l.y, 0, this.srcH - l.h);
    const lim = Math.floor(Math.min(l.w, l.h) / 2);
    l.r_tl = clamp(l.r_tl | 0, 0, lim);
    l.r_tr = clamp(l.r_tr | 0, 0, lim);
    l.r_bl = clamp(l.r_bl | 0, 0, lim);
    l.r_br = clamp(l.r_br | 0, 0, lim);
  }
  clampLayersToBounds() {
    if (!this.srcW) return;
    this.state.layers.forEach(l => this.clampLayer(l));
    this.state.layers = this.state.layers.filter(l => l.w > 0 && l.h > 0);
  }
  deleteLayer(id) {
    const i = this.state.layers.findIndex(l => String(l.id) === String(id));
    if (i < 0) return;
    this.state.layers.splice(i, 1);
    if (String(this.state.selected) === String(id)) this.state.selected = null;
    this.saveState(); this.render();
  }
  selectLayer(id, save = true) {
    this.state.selected = id;
    this.listEl.querySelectorAll(".ets-row").forEach(r => r.classList.toggle("sel", String(r.dataset.id) === String(id)));
    this.syncPromptPanel(); this.draw();
    if (save) this.saveState();
  }

  /* ===== 层列表 ===== */
  buildList() {
    const s = this.state;
    const manual = s.mode === "manual";
    let html = "";
    if (!manual) {
      const tiles = this.unifiedTiles();
      html += `<div class="ets-row gaprow" data-id="u">
<span class="ets-badge" style="background:#93a7c9">U</span>
<div class="ets-rowmain"><div class="ets-rowparams">
<span>Unified grid · ${tiles.length} tiles · read-only</span></div></div>
</div>`;
    } else {
      s.layers.forEach((l, i) => {
        const upDisabled = !s.enable_layer_upscale; 
        html += `<div class="ets-row ${l.id === s.selected ? "sel" : ""}" data-id="${l.id}">
<div class="ets-thumb"><canvas width="44" height="33" data-thumb="${l.id}"></canvas></div>
<span class="ets-badge" style="background:${l.color}">${i + 1}</span>
<div class="ets-rowmain">
  <div class="ets-rowparams">
    <label title="该图层独立的放大倍数 | Independent upscale factor for this layer">upscale<input type="number" step="0.1" min="0.1" max="16" value="${l.upscale}" data-f="upscale" ${upDisabled ? 'disabled style="opacity:0.4"' : ''}></label>
  </div>
  <div class="ets-rowparams">
    <label title="该图层内部横向切分的列数 | Number of columns to split this layer">cols<input type="number" min="1" max="16" value="${l.cols}" data-f="cols"></label>
    <label title="该图层内部纵向切分的行数 | Number of rows to split this layer">rows<input type="number" min="1" max="16" value="${l.rows}" data-f="rows"></label>
  </div>
</div>
<button class="ets-del" title="删除此图层 | Delete this layer">✕</button>
</div>`;
      });
      if (s.fill_gaps) {
        const n = this.gapRectsOut(s.layers.map(l => this.layerRegionOut(l))).length;
        html += `<div class="ets-row gaprow" data-id="g">
<span class="ets-badge" style="background:#7b8494">G</span>
<div class="ets-rowmain"><div class="ets-rowparams">
<span>gap fill · ${n} tiles · max ${s.gap_max_px}px</span>
</div></div>
</div>`;
      }
      if (!s.layers.length) html += `<div class="ets-hint" style="padding:8px;color:#718096">
Ctrl + drag on canvas to draw a layer box</div>`;
    }
    
    this.listEl.innerHTML = html;
    this.countEl.textContent = this.srcW
      ? `${this.totalTileCount()} tiles · ${this.outImageSize().join("×")}px`
      : "no image loaded";

    if (manual) this.listEl.querySelectorAll("canvas[data-thumb]").forEach(cv => {
      const l = s.layers.find(x => String(x.id) === cv.dataset.thumb);
      if (l) this.drawThumb(cv, l);
    });
    if (manual) this.listEl.querySelectorAll(".ets-row[data-id]:not(.gaprow)").forEach(row => {
      const id = Number(row.dataset.id) || row.dataset.id;
      row.addEventListener("pointerdown", e => this.onRowDown(e, id));
      
      row.querySelector(".ets-del").onclick = e => { e.stopPropagation(); this.deleteLayer(id); };
      
      row.querySelectorAll("input[data-f]").forEach(inp => {
        // 使用 input 实时更新，不触发全量重绘
        inp.addEventListener("input", () => {
          const l = s.layers.find(x => String(x.id) === String(id));
          if (!l) return;
          const f = inp.dataset.f;
          if (f === "upscale") l.upscale = clamp(parseFloat(inp.value) || 1, 0.1, 16);
          if (f === "cols") l.cols = clamp(Math.round(parseFloat(inp.value)) || 1, 1, 16);
          if (f === "rows") l.rows = clamp(Math.round(parseFloat(inp.value)) || 1, 1, 16);
          this.saveState(); 
          this.draw(); 
        });
        // 失去焦点时同步数值，且不触发整个页面的重建
        inp.addEventListener("change", () => {
          const l = s.layers.find(x => String(x.id) === String(id));
          if (!l) return;
          const f = inp.dataset.f;
          if (f === "upscale") inp.value = l.upscale;
          if (f === "cols") inp.value = l.cols;
          if (f === "rows") inp.value = l.rows;
        });
      });
    });
    this.updateScrollZones();
  }
  drawThumb(cv, l) {
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, cv.width, cv.height);
    const im = this.imgEl;
    if (!im?.naturalWidth || !this.srcW) return;
    const fx = im.naturalWidth / this.srcW, fy = im.naturalHeight / this.srcH;
    const sx = l.x * fx, sy = l.y * fy, sw = Math.max(1, l.w * fx), sh = Math.max(1, l.h * fy);
    const ar = sw / sh, cw = cv.width, ch = cv.height;
    let dw = cw, dh = cw / ar;
    if (dh > ch) { dh = ch; dw = ch * ar; }
    try { ctx.drawImage(im, sx, sy, sw, sh, (cw - dw) / 2, (ch - dh) / 2, dw, dh); } catch (_) {}
  }

  /* ---- 行选中 + 拖拽排序 ---- */
  onRowDown(e, id) {
    if (e.button !== 0) return;
    if (e.target.closest("input,button,textarea")) return;
    this.pending = { id, y0: e.clientY, moved: false };
    this.selectLayer(id, true);
    this._docMove = (ev) => this.onDocMove(ev);
    this._docUp = (ev) => this.onDocUp(ev);
    document.addEventListener("pointermove", this._docMove);
    document.addEventListener("pointerup", this._docUp);
  }
  onDocMove(ev) {
    const p = this.pending;
    if (!p) return;
    if (!p.moved) {
      if (Math.abs(ev.clientY - p.y0) <= 4 || this.state.mode !== "manual") return;
      p.moved = true;
      document.body.classList.add("ets-reordering");
      this.insertEl = document.createElement("div");
      this.insertEl.className = "ets-insert";
      this.listEl.appendChild(this.insertEl);
    }
    const rows = [...this.listEl.querySelectorAll('.ets-row[data-id]:not(.gaprow)')];
    let idx = rows.length, refY = null;
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i].getBoundingClientRect();
      if (ev.clientY < r.top + r.height / 2) { idx = i; refY = r.top; break; }
    }
    if (refY == null && rows.length) refY = rows[rows.length - 1].getBoundingClientRect().bottom;
    if (refY != null) {
      const lr = this.listEl.getBoundingClientRect();
      this.insertEl.style.top = (refY - lr.top + this.listEl.scrollTop) + "px";
    }
    this.reorder = { id: p.id, idx };
  }
  onDocUp() {
    const r = this.reorder;
    this.removeDocDragListeners();
    if (r) {
      const from = this.state.layers.findIndex(l => String(l.id) === String(r.id));
      if (from >= 0) {
        const [item] = this.state.layers.splice(from, 1);
        const to = clamp(r.idx > from ? r.idx - 1 : r.idx, 0, this.state.layers.length);
        this.state.layers.splice(to, 0, item);
      }
    }
    this.reorder = null; this.pending = null;
    this.saveState(); this.render();
  }
  removeDocDragListeners() {
    if (this._docMove) document.removeEventListener("pointermove", this._docMove);
    if (this._docUp) document.removeEventListener("pointerup", this._docUp);
    this._docMove = this._docUp = null;
    document.body.classList.remove("ets-reordering");
    this.insertEl?.remove(); this.insertEl = null;
  }

  /* ===== 提示词面板 ===== */
  promptTarget() {
    const s = this.state;
    if (s.prompt_tab === "layer") {
      const l = s.layers.find(x => String(x.id) === String(s.selected));
      return l ? { obj: l, pk: "prompt", nk: "negative" } : null;
    }
    return { obj: s, pk: "global_prompt", nk: "global_negative" };
  }
  syncPromptPanel() {
    const s = this.state, t = this.promptTarget();
    this.root.querySelectorAll("[data-ptab]").forEach(b => b.classList.toggle("on", b.dataset.ptab === s.prompt_tab));
    const layerMode = s.prompt_tab === "layer";
    this.pEl.disabled = this.nEl.disabled = (layerMode && !t);
    this.pEl.placeholder = (layerMode && !t) ? "select a layer to edit its prompt" : "positive prompt";
    this.nEl.placeholder = (layerMode && !t) ? "select a layer to edit its prompt" : "negative prompt";
    this.pEl.value = t ? (t.obj[t.pk] || "") : "";
    this.nEl.value = t ? (t.obj[t.nk] || "") : "";
    this.hintEl.textContent = layerMode
      ? (t ? "editing selected layer" : "select a layer to edit its prompt")
      : "applies to every tile";
  }

  /* ===== YOLO / SAM3.1 自动检测 ===== */
  async loadModels(force = false) {
    if (this._modelsLoading) return this._modelsLoading;
    if (!force && this._models) return this._models;
    const p = api.fetchApi("/element_tile_edit/models")
      .then(r => { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); })
      .then(j => {
        this._models = {
          yolo: Array.isArray(j?.yolo) ? j.yolo : [],
          sam3: Array.isArray(j?.sam3) ? j.sam3 : [],
        };
        this._doptSig = "";
        this.syncDetectUI();
        return this._models;
      })
      .catch(e => {
        console.warn("[TileSplit] load detector models failed:", e);
        if (!this._models) this._models = { yolo: [], sam3: [] };
        this.syncDetectUI();
        return this._models;
      })
      .finally(() => { this._modelsLoading = null; });
    this._modelsLoading = p;
    return p;
  }

  _detectMode() { return this.state.detect_mode === "sam3" ? "sam3" : "yolo"; }

  // 读取某个 YOLO 模型的类别表（缓存）。返回 [{id, name}, ...]
  loadClasses(model, force = false) {
    if (!model) return Promise.resolve(null);
    if (!force && this._clsCache[model]) return Promise.resolve(this._clsCache[model]);
    if (this._clsLoading[model]) return this._clsLoading[model];
    const p = api.fetchApi("/element_tile_edit/yolo_classes?model=" + encodeURIComponent(model))
      .then(r => { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); })
      .then(j => {
        const cls = Array.isArray(j?.classes) ? j.classes : [];
        this._clsCache[model] = cls;
        if (this._detectModel("yolo") === model) this.syncDetectUI();
        return cls;
      })
      .catch(e => {
        console.warn("[TileSplit] load yolo classes failed:", e);
        if (!this._clsCache[model]) this._clsCache[model] = [];
        if (this._detectModel("yolo") === model) this.syncDetectUI();
        return [];
      })
      .finally(() => { delete this._clsLoading[model]; });
    this._clsLoading[model] = p;
    return p;
  }

  // 过滤词与模型类别表完全不匹配时返回提示文本；有命中/无过滤/无类别信息时返回 null
  _filterMissMsg(prompt, classes) {
    const toks = String(prompt || "").split(",").map(t => t.trim().toLowerCase()).filter(Boolean);
    const cls = (Array.isArray(classes) ? classes : []).map(c =>
      (c && typeof c === "object") ? { id: c.id, name: String(c.name ?? "") } : { id: null, name: String(c) });
    if (!toks.length || !cls.length) return null;
    const hit = toks.some(t => cls.some(c => {
      const ll = c.name.toLowerCase();
      return t === ll || (c.id != null && t === String(c.id)) || (ll && ll.includes(t));
    }));
    if (hit) return null;
    const names = cls.map(c => c.name).filter(Boolean);
    return `filter "${String(prompt).trim()}" matched no class — model classes: ${names.slice(0, 8).join(", ")}` +
      (names.length > 8 ? ` … (+${names.length - 8})` : "");
  }

  _detectZeroMsg(prompt, classes, rawCount) {
    const cls = Array.isArray(classes) ? classes : [];
    const names = cls.map(c => (c && typeof c === "object") ? c.name : c).filter(Boolean);
    const miss = this._filterMissMsg(prompt, cls);
    if (miss) return miss;
    if (names.length && String(prompt || "").trim() && rawCount > 0) {
      return `filter "${String(prompt).trim()}": 0 matched — model classes: ${names.slice(0, 8).join(", ")}`;
    }
    if (names.length) {
      return `YOLO: 0 box(es) — try lower conf · model classes: ${names.slice(0, 8).join(", ")}`;
    }
    return "";
  }

  _detectModel(mode = this._detectMode()) {
    const s = this.state;
    return mode === "sam3" ? (s.detect_sam_model || "") : (s.detect_yolo_model || "");
  }

  syncDetectUI() {
    if (!this.dwrapEl) return;
    const s = this.state, mode = this._detectMode(), sam = mode === "sam3";
    // 双态按钮：显示当前状态（yolo / sam3.1），点击切换
    this.dstateBtn.textContent = sam ? "sam3.1" : "yolo";
    this.dstateBtn.dataset.dstate = mode;
    this.dstateBtn.title = sam
      ? "当前：SAM3.1（文本提示，更精确）— 点击切换为 YOLO | Now: SAM3.1 (text-prompted) — click to switch to YOLO"
      : "当前：YOLO（速度快）— 点击切换为 SAM3.1 | Now: YOLO (fast) — click to switch to SAM3.1";

    // 一个下拉列表按状态复用：yolo 状态列 YOLO 模型，sam3 状态列 SAM3.1 模型
    const list = (this._models && this._models[mode]) || [];
    let curVal = this._detectModel(mode);
    // 旧工作流里保存的可能是 .pt 路径；若同名 .safetensors 已转换出来，自动切到 .safetensors
    if (curVal && list.length && !list.some(m => m.value === curVal)) {
      const twin = curVal.replace(/\.pt$/i, ".safetensors");
      if (twin !== curVal && list.some(m => m.value === twin)) {
        curVal = twin;
        if (mode === "sam3") s.detect_sam_model = twin; else s.detect_yolo_model = twin;
        if (typeof this.saveState === "function") this.saveState();
      }
    }
    const sig = mode + "|" + (this._models ? "1" : "0") + "|" +
      list.map(m => m.value + "|" + (m.label || "") + "|" + (m.group || "")).join(",");
    if (this._doptSig !== sig) {
      this._doptSig = sig;
      const sel = this.dmodelSel;
      sel.innerHTML = "";
      const addOpt = (parent, value, text) => {
        const o = document.createElement("option");
        o.value = value; o.textContent = text; parent.appendChild(o); return o;
      };
      addOpt(sel, "", "— off —");
      const groups = new Map();
      for (const m of list) {
        const g = m.group || mode;
        if (!groups.has(g)) groups.set(g, []);
        groups.get(g).push(m);
      }
      for (const [g, arr] of groups) {
        const og = document.createElement("optgroup"); og.label = g;
        for (const m of arr) addOpt(og, m.value, m.label || m.value);
        sel.appendChild(og);
      }
      if (curVal && !list.some(m => m.value === curVal)) addOpt(sel, curVal, "⚠ " + curVal);
      sel.value = curVal;
    }
    if (document.activeElement !== this.dmodelSel) this.dmodelSel.value = curVal;

    // YOLO 模式：显示当前模型能检测的类别（选中模型时自动拉取），并按其类别名给出过滤示例
    const yCls = (!sam && curVal) ? (this._clsCache[curVal] || null) : null;
    if (!sam && curVal && !yCls && !this._clsLoading[curVal]) this.loadClasses(curVal);
    if (this.dclassEl) {
      if (sam) {
        this.dclassEl.style.display = "none";
        this.dclassEl.textContent = "";
        this.dclassEl.title = "";
      } else {
        this.dclassEl.style.display = "";
        if (!curVal) {
          this.dclassEl.textContent = "";
          this.dclassEl.title = "选择 YOLO 模型后显示其可检测的类别 | Select a YOLO model to see the classes it detects";
        } else if (!yCls) {
          this.dclassEl.textContent = "classes: …";
          this.dclassEl.title = "读取模型类别中… | loading model classes…";
        } else if (!yCls.length) {
          this.dclassEl.textContent = "classes: ?";
          this.dclassEl.title = "无法读取该模型的类别表 | could not read class names from this model";
        } else {
          const yn = yCls.map(c => c.name).filter(Boolean);
          this.dclassEl.textContent = "classes: " + yn.join(", ");
          this.dclassEl.title = "该 YOLO 模型可检测的类别（class filter 可填名称或 ID）| Classes this model detects (use name or ID in class filter): " +
            yCls.map(c => `${c.id}:${c.name}`).join(", ");
        }
      }
    }
    const yFirst = (yCls && yCls.length) ? String(yCls[0].name) : "";
    this.dpromptEl.placeholder = sam ? "prompt (e.g. face)" : (yFirst ? ("filter: " + yFirst) : "class filter");
    this.dpromptEl.classList.toggle("sam", sam);
    this.dpromptEl.title = sam
      ? "SAM3.1 文本提示（必填）：逗号分隔多个目标，可用 名称:数量 限定（如 face:5） | SAM3.1 text prompt (required): comma-separated, optional 'name:N'"
      : ("YOLO 类别过滤（可选）：逗号分隔类别名/ID，留空=全部类别 | Optional YOLO class filter, comma-separated names/IDs; empty = all" +
        (yCls && yCls.length ? " | 当前模型类别: " + yCls.map(c => `${c.name}(${c.id})`).join(", ") : ""));
    const pval = sam ? (s.detect_prompt || "") : (s.detect_filter || "");
    if (document.activeElement !== this.dpromptEl) this.dpromptEl.value = pval;

    const confVal = sam ? (s.detect_sam_conf ?? 0.5) : (s.detect_yolo_conf ?? 0.25);
    if (document.activeElement !== this.dconfEl) this.dconfEl.value = confVal;
    this.dconfEl.title = sam ? "SAM3.1 置信度阈值 (0-1) | SAM3.1 confidence threshold" : "YOLO 置信度阈值 (0-1) | YOLO confidence threshold";
    this.dmaxWrap.style.display = sam ? "" : "none";
    if (document.activeElement !== this.dmaxEl) this.dmaxEl.value = s.detect_max ?? 8;
    if (document.activeElement !== this.dlockEl) this.dlockEl.checked = s.detect_lock !== false;

    // 已接 image 端口但上游是采样器输出时，画布还没出图（srcW=0）也允许点 detect：
    // 点击后先隔离执行上游拿到图像，再自动继续检测
    this.detectBtn.disabled = !!this._detecting || (!this.srcW && !this.inputConnected());
    this.detectBtn.textContent = this._detecting ? "…" : "detect";
    this.detectBtn.title = this.inputConnected() && !this.srcW && !this._pendingDetect
      ? "立即检测当前图像中的目标并生成框图层（上游图像尚未生成：点击会先运行到本节点，出图后自动检测）"
      : "立即检测当前图像中的目标并生成框图层 | Detect objects in the current image now";
  }

  _clearPendingDetect(statusMsg) {
    if (!this._pendingDetect && !this._pendingDetectTimer) return false;
    this._pendingDetect = false;
    clearTimeout(this._pendingDetectTimer);
    this._pendingDetectTimer = 0;
    this._runHash = null;
    this._detecting = false;
    this.syncDetectUI();
    if (statusMsg) this.status(statusMsg);
    return true;
  }

  dropAutoLayers() {
    const before = this.state.layers.length;
    this.state.layers = this.state.layers.filter(l => !l.auto);
    if (this.state.layers.length !== before) {
      if (!this.state.layers.some(l => l.id === this.state.selected)) this.state.selected = null;
      this.saveState();
    }
  }

  detectImageRef() {
    const s = this.state;
    if (this.inputConnected()) {
      const up = this.upstreamImageRef();
      if (up && up.filename) return up;
      const sig = this._upstreamSig();
      let pr = s.preview_ref || this._previewRef;
      // 旧连接留下的预览（up 签名不一致）不能当当前输入图像送去检测
      if (pr && pr.up && pr.up !== sig) pr = null;
      if (pr && pr.filename) return { filename: pr.filename, subfolder: pr.subfolder || "", type: pr.type || "input" };
      return null;
    }
    return (s.source && s.source.filename) ? s.source : null;
  }

  async runDetect() {
    if (this._detecting || this._detectPrep) return;
    if (this._pendingDetect) {
      this.status("waiting for upstream image — detect starts automatically");
      return;
    }
    const s = this.state, mode = this._detectMode(), sam = mode === "sam3";
    const model = this._detectModel(mode);
    if (!model) { this.status("select a " + (sam ? "SAM3.1" : "YOLO") + " model first"); return; }
    const prompt = String(this.dpromptEl.value || "");
    if (sam) s.detect_prompt = prompt; else s.detect_filter = prompt;
    if (sam && !prompt.trim()) {
      this.status("SAM3.1 needs a text prompt (e.g. face)");
      this.dpromptEl.focus();
      return;
    }
    if (!this.srcW && !this.inputConnected()) { this.status("no image loaded"); return; }
    this._detectPrep = true;
    let ref = null, curHash = "";
    try {
      ref = this.detectImageRef();
      // 上游是采样器 / VAEDecode 等需要执行才出图的节点：检查画布上的预览是否对应当前上游参数
      // （用户可能改了提示词 / seed / 模型 / 上游图片）。预览过期或还没有预览 → 先重跑上游再检测
      if (this._useExistingPreview) {
        this._useExistingPreview = false;
      } else if (this.inputConnected() && !this.upstreamImageRef()) {
        curHash = await this._computeUpstreamHash();
        const pr = this.state.preview_ref || this._previewRef;
        const sig = this._upstreamSig();
        if (curHash && ref) {
          const fresh = !!(pr && pr.up === sig && pr.up_hash && pr.up_hash === curHash);
          if (!fresh) ref = null;
        }
      } else {
        this._useExistingPreview = false;
      }
    } finally {
      this._detectPrep = false;
    }
    if (this._detecting) return;
    if (!ref) {
      if (this.inputConnected()) {
        // 上游接的是采样器/解码器等（没有可直接读取的图像文件），或上游参数已改动：
        // 先隔离运行到本节点，等 onExecuted 把新预览图送回来，_adoptDims 里自动继续检测
        this._pendingDetect = true;
        this._detecting = true;
        this._runHash = curHash || null;
        this.syncDetectUI();
        this.status("upstream image not computed yet — running to this node, detect continues automatically…");
        clearTimeout(this._pendingDetectTimer);
        this._pendingDetectTimer = setTimeout(() => {
          this._clearPendingDetect("upstream image timeout — press ▶ once, then detect");
        }, 300000);
        try {
          await eeRunIsolatedPromptCore(this.node, "TileSplit");
        } catch (e) {
          this._clearPendingDetect("run failed: " + (e?.message || e));
        }
        return;
      }
      this.status("no image file yet — run the workflow once, then detect");
      return;
    }
    const conf = sam ? (s.detect_sam_conf ?? 0.5) : (s.detect_yolo_conf ?? 0.25);
    this._detecting = true; this.syncDetectUI();
    this.status(sam ? "SAM3.1 detecting…" : "YOLO detecting…");
    try {
      const res = await api.fetchApi("/element_tile_edit/detect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode, model, prompt, conf, max_det: s.detect_max || 8, image: ref }),
      });
      let j = {};
      try { j = await res.json(); } catch (_) {}
      if (!res.ok || j.error) throw new Error(j.error || ("HTTP " + res.status));
      const boxes = Array.isArray(j.boxes) ? j.boxes : [];
      const iw = (j.image_size && j.image_size[0]) || this.srcW;
      const ih = (j.image_size && j.image_size[1]) || this.srcH;
      const n = this.applyDetections(boxes, { sx: this.srcW / iw, sy: this.srcH / ih });
      const cls = Array.isArray(j.classes) ? j.classes : [];
      if (!sam && cls.length) {
        this._clsCache[model] = cls;
        this.syncDetectUI();
      }
      let msg = `${sam ? "SAM3.1" : "YOLO"}: ${n} box(es) · ${j.elapsed ?? "?"}s`;
      if (!sam && n === 0) {
        const zmsg = this._detectZeroMsg(prompt, cls, Number(j.raw_count) || 0);
        if (zmsg) msg = zmsg;
      }
      this.status(msg);
    } catch (e) {
      console.warn("[TileSplit] detect failed:", e);
      this.status("detect failed: " + (e?.message || e));
    } finally {
      this._detecting = false; this.syncDetectUI();
    }
  }

  /* 把检测结果转成图层（与手绘框同一套吸附/约束逻辑），替换旧的自动检测层，保留手绘层 */
  applyDetections(boxes, opt = {}) {
    const s = this.state;
    if (!this.srcW || !this.srcH) return 0;
    const sx = opt.sx ?? 1, sy = opt.sy ?? 1;
    const div = s.div || 16, min = div * MIN_DIVS;
    s.layers = s.layers.filter(l => !l.auto);
    let added = 0, lastId = null;
    for (const b of (boxes || [])) {
      const bx = Number(b.x) || 0, by = Number(b.y) || 0, bw = Number(b.w) || 0, bh = Number(b.h) || 0;
      const x1 = clamp(bx * sx, 0, this.srcW), y1 = clamp(by * sy, 0, this.srcH);
      const x2 = clamp((bx + bw) * sx, 0, this.srcW), y2 = clamp((by + bh) * sy, 0, this.srcH);
      if (x2 - x1 < 1 || y2 - y1 < 1) continue;
      const x = clamp(snap(x1, div), 0, Math.max(0, this.srcW - min));
      const y = clamp(snap(y1, div), 0, Math.max(0, this.srcH - min));
      const w = clamp(snap(x2 - x1, div), min, this.srcW - x);
      const h = clamp(snap(y2 - y1, div), min, this.srcH - y);
      if (w <= 0 || h <= 0) continue;
      const id = Date.now() + Math.floor(Math.random() * 100000) + added;
      s.layers.push({
        id, color: this.nextColor(), x, y, w, h,
        upscale: s.unified.upscale, cols: 1, rows: 1, prompt: "", negative: "",
        r_tl: 0, r_tr: 0, r_bl: 0, r_br: 0,
        auto: true, label: b.label || "", score: (b.score ?? null),
      });
      lastId = id; added++;
    }
    if (added) s.selected = lastId;
    this.saveState(); this.render();
    return added;
  }

  /* ===== 状态/头部同步 ===== */
  syncLoadButton() {
    if (!this.loadBtn) return;
    const connected = this.inputConnected();
    this.loadBtn.disabled = connected;
    this.loadBtn.title = connected
      ? "Image input connected — local load disabled\n(disconnect the image input to load a local image)"
      : "加载本地图像文件 | Load image file";
  }
  
  syncHead() {
    const s = this.state;
    this.root.classList.toggle("m-manual", s.mode === "manual");
    this.root.classList.toggle("m-count", s.mode === "count");
    this.root.classList.toggle("m-size", s.mode === "size");
    this.root.querySelectorAll("[data-mode]").forEach(b => b.classList.toggle("on", b.dataset.mode === s.mode));
    const set = (id, v) => {
      const el = this.root.querySelector("#" + id);
      if (el && document.activeElement !== el) el.value = v;
    };
    set("ets-div", s.div); set("ets-uup", s.unified.upscale);
    set("ets-ucols", s.unified.columns); set("ets-urows", s.unified.rows);
    set("ets-utile", s.unified.tile_size);
    set("ets-ovpx", s.overlap_px); set("ets-ovpct", s.overlap_pct);
    set("ets-emaskpct", s.edge_mask_pct);
    set("ets-emaskf", s.edge_mask_feather);
    set("ets-gmax", s.gap_max_px);

    const emask = this.root.querySelector("#ets-emask");
    if (document.activeElement !== emask) emask.checked = !!s.enable_mask;
    for (const id of ["#ets-emaskpct-wrap", "#ets-emaskf-wrap"]) {
      const wrap = this.root.querySelector(id);
      if (wrap) wrap.style.display = s.enable_mask ? "" : "none";
    }
	
    const fg = this.root.querySelector("#ets-fg");
    if (document.activeElement !== fg) fg.checked = !!s.fill_gaps;

    const lup = this.root.querySelector("#ets-lup");
    if (document.activeElement !== lup) lup.checked = !!s.enable_layer_upscale;

    const gapp = this.root.querySelector("#ets-gappend");
    if (document.activeElement !== gapp) gapp.checked = !!s.global_append;
	
    this.root.querySelectorAll('.ets-ov-toggle').forEach(btn => {
      btn.classList.toggle("ovon", s.overlap_mode === btn.dataset.ov);
    });
    this.syncLoadButton();
    this.syncDetectUI();
  }
  render() {
    this.syncHead(); this.layoutCanvas(); this.buildList(); this.draw(); this.syncPromptPanel();
    const hasImg = !!(this.srcW && this.imgEl.getAttribute("src"));
    this.imgEl.style.display = hasImg ? "" : "none";
    if (!this.srcW) {
      this.placeholderEl.style.display = "flex";
      this.placeholderEl.textContent = this.inputConnected()
        ? "image input connected — press ▶ (run to this node) once to display it\nor click detect: it runs the upstream image first, then detects automatically"
        : "drop / paste an image here, or click to load a file\n(image input port takes priority)";
    } else this.placeholderEl.style.display = "none";
  }
  status(msg) {
    this._statusAt = Date.now();
    this.statusEl.textContent = msg;
    clearTimeout(this._statusTimer);
    this._statusTimer = setTimeout(() => this.refreshStatus(), 2500);
  }
  refreshStatus() {
    if (Date.now() - (this._statusAt || 0) < 2500) return;
    this.statusEl.textContent = "";
  }
}

TileSplitUI.prototype._adoptDims = function (w, h) {
  const changed = (this.state.src_w | 0) !== w || (this.state.src_h | 0) !== h;
  this.srcW = w;
  this.srcH = h;
  if (changed) {
    this.state.src_w = w;
    this.state.src_h = h;
    this.state.layers = [];
    this.state.selected = null;
  }
  this.clampLayersToBounds();
  this.saveState();
  this.layoutCanvas();
  this.render();
  // 点击 detect 时上游图像还没生成 → 刚拿到预览图：自动继续检测
  if (this._pendingDetect) {
    this._clearPendingDetect();
    setTimeout(() => { try { this.runDetect(); } catch (_) {} }, 30);
  }
};

TileSplitUI.prototype.attachImageHooks = function () {
  this.imgEl.addEventListener("load", () => {
    const nw = this.imgEl.naturalWidth, nh = this.imgEl.naturalHeight;
    if (!nw || !nh) return;
    if (this._loadedMeta && this._loadedMeta.url === this.imgEl.src
      && this._loadedMeta.w > 0 && this._loadedMeta.h > 0) {
      this._adoptDims(this._loadedMeta.w, this._loadedMeta.h);
      return;
    }
    const rw = this.state.src_w | 0, rh = this.state.src_h | 0;
    if (rw === nw && rh === nh) { this._adoptDims(nw, nh); return; }
    if (rw && rh && Math.max(rw, rh) > PREVIEW_MAX_EDGE) {
      const rRec = rw / rh, rNat = nw / nh;
      if (nw <= rw && nh <= rh && Math.abs(rRec - rNat) / rRec < 0.02) {
        this._adoptDims(rw, rh);
        return;
      }
    }
    this._adoptDims(nw, nh);
  });

  this.imgEl.addEventListener("error", () => {
    console.warn("[TileSplit] img load failed:", (this.imgEl.src || "").slice(0, 120));
    if (this._imgKind === "source") {
      const ref = this.state.preview_ref || this._previewRef;
      if (ref && ref.filename) {
        this.setImg(this.imgUrl(ref) + "&cb=" + Date.now(), "preview", ref);
        return;
      }
    }
    if (this._pendingDetect) this._clearPendingDetect("image failed to load");
    else this.status("image failed to load");
  });
};

app.registerExtension({
  name: "Element.TileSplitUI",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "ElementTileSplit") return;
    installStyles();

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated?.apply(this, arguments);
      const node = this;
      hideWidgetAndSlot(node, "layout_data");
      node.__etsFresh = true;

      const root = document.createElement("div");
      root.style.position = "absolute";
      root.style.inset = "0";
      const wrapper = document.createElement("div");
      wrapper.style.position = "relative";
      wrapper.style.width = "100%";
      wrapper.style.height = "100%";
      wrapper.appendChild(root);

      const domWidget = node.addDOMWidget("tile_split_ui", "div", wrapper, { serialize: false });
      domWidget.serialize = false;
      domWidget.serializeValue = () => undefined;

      let stateWidget = node.widgets?.find(w => w.name === "layout_data");
      if (stateWidget) bindStateWidget(node, stateWidget);
      else setTimeout(() => bindStateWidget(node, node.widgets?.find(w => w.name === "layout_data")), 0);

      node.__ets = new TileSplitUI(node, root, stateWidget);
	  node.__ets.hookUpstreamWidget();
      node.__ets.attachImageHooks();

      const MIN_NODE_WIDTH = 420;
      const MIN_NODE_HEIGHT = 460;
      const origComputeSize = node.computeSize;
      node.computeSize = function (out) {
        const size = origComputeSize ? origComputeSize.apply(this, arguments) : [MIN_NODE_WIDTH, MIN_NODE_HEIGHT];
        if (size[0] < MIN_NODE_WIDTH) size[0] = MIN_NODE_WIDTH;
        if (size[1] < MIN_NODE_HEIGHT) size[1] = MIN_NODE_HEIGHT;
        return size;
      };
      if (typeof node.id !== "number" || node.id < 0) node.size = [700, 640];
      node.onResize = function () {
        node.__ets?.layoutCanvas();
        node.__ets?.draw();
        node.setDirtyCanvas?.(true, true);
      };
      return r;
    };

    const onConn = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function () {
      const r = onConn?.apply(this, arguments);
      clearTimeout(this.__etsConnT);
      this.__etsConnT = setTimeout(() => {
        this.__ets?.hookUpstreamWidget();
        this.__ets?.bindImageSource();
        this.__ets?.syncLoadButton();
        this.__ets?.syncDetectUI();
      }, 250);
      return r;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure?.apply(this, arguments);
      this.__etsFresh = false;
      if (this.__ets && !this.__ets.stateWidget) {
        bindStateWidget(this, this.widgets?.find(w => w.name === "layout_data"));
      }
      this.__ets?.forceReload();
      return r;
    };

    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (output) {
      onExecuted?.apply(this, arguments);
      this.__ets?._handleExecuted(output);
    };

    const onRemoved = nodeType.prototype.onRemoved;
    nodeType.prototype.onRemoved = function () {
      if (this.__ets) { try { ETS_UPSTREAM.delete(this.__ets); } catch (_) {} }
      this.__ets?.detachEvents();
      this.__ets = null;
      return onRemoved?.apply(this, arguments);
    };
  },
});