"""Floor plan import: DXF, SVG, or image → MuJoCo scene objects.

DXF  : reads LINE, LWPOLYLINE, POLYLINE, WALL entities → wall segments → SceneObject boxes.
SVG  : reads <line>, <rect>, <polyline>, <path> (M/L/Z only) → same.
Image: delegates to scene_vision (Gemini) with the prompt tuned for floor plans.

All coordinates are scaled to metres. The scene is centred on the floor plan's bounding box.
Wall thickness defaults to 0.2 m. Wall height defaults to 2.5 m (factory standard).
"""
from __future__ import annotations

import io
import logging
import math
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("roboforge.floorplan")

WALL_H = 2.5      # metres
WALL_T = 0.2      # thickness
MIN_SEG = 0.15    # ignore segments shorter than this (noise)


# ------------------------------------------------------------------ geometry helpers
def _seg_box(x0: float, y0: float, x1: float, y1: float, h: float, t: float) -> Optional[Dict]:
    length = math.hypot(x1 - x0, y1 - y0)
    if length < MIN_SEG:
        return None
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    yaw = math.degrees(math.atan2(y1 - y0, x1 - x0))
    return dict(type="box", position=[round(cx, 3), round(cy, 3), round(h / 2, 3)],
                rotation=[0.0, 0.0, round(yaw, 2)],
                size=[round(length / 2, 3), round(t / 2, 3), round(h / 2, 3)],
                color="#8892b0", is_static=True, mass=500.0)


def _centre(segs: List[Tuple]) -> List[Tuple]:
    if not segs:
        return segs
    xs = [v for s in segs for v in (s[0], s[2])]
    ys = [v for s in segs for v in (s[1], s[3])]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    return [(x0 - cx, y0 - cy, x1 - cx, y1 - cy) for x0, y0, x1, y1 in segs]


# ------------------------------------------------------------------ DXF
def _dxf_segments(text: str, scale: float) -> List[Tuple]:
    segs: List[Tuple] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        code = lines[i].strip()
        i += 1
        if i >= len(lines):
            break
        val = lines[i].strip()
        i += 1
        if code == "0" and val in ("LINE",):
            coords: Dict[str, float] = {}
            while i < len(lines) - 1:
                c2 = lines[i].strip(); v2 = lines[i + 1].strip(); i += 2
                if c2 == "0":
                    i -= 2
                    break
                try:
                    coords[c2] = float(v2)
                except ValueError:
                    pass
            x0 = coords.get("10", 0.0) * scale; y0 = coords.get("20", 0.0) * scale
            x1 = coords.get("11", 0.0) * scale; y1 = coords.get("21", 0.0) * scale
            segs.append((x0, y0, x1, y1))
        elif code == "0" and val in ("LWPOLYLINE", "POLYLINE"):
            pts: List[Tuple[float, float]] = []
            closed = False
            while i < len(lines) - 1:
                c2 = lines[i].strip(); v2 = lines[i + 1].strip(); i += 2
                if c2 == "0":
                    i -= 2
                    break
                if c2 == "70":
                    try:
                        closed = bool(int(v2) & 1)
                    except ValueError:
                        pass
                try:
                    fv = float(v2)
                    if c2 == "10":
                        pts.append((fv * scale, 0.0))
                    elif c2 == "20" and pts:
                        pts[-1] = (pts[-1][0], fv * scale)
                except ValueError:
                    pass
            for j in range(len(pts) - 1):
                segs.append((pts[j][0], pts[j][1], pts[j + 1][0], pts[j + 1][1]))
            if closed and len(pts) > 2:
                segs.append((pts[-1][0], pts[-1][1], pts[0][0], pts[0][1]))
    return segs


# ------------------------------------------------------------------ SVG
def _svg_segments(text: str, scale: float) -> List[Tuple]:
    segs: List[Tuple] = []
    ns = {"svg": "http://www.w3.org/2000/svg"}
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return segs
    # Determine SVG scale from width/viewBox
    vb = root.get("viewBox", "")
    w_attr = root.get("width", "")
    svg_scale = 1.0
    if vb and w_attr:
        try:
            vb_w = float(vb.split()[2])
            pw = float(re.sub(r"[^0-9.]", "", w_attr) or vb_w)
            svg_scale = pw / vb_w if vb_w else 1.0
        except (ValueError, IndexError, ZeroDivisionError):
            pass
    s = scale / (svg_scale or 1.0)

    def _all(tag):
        return root.iter(tag) or root.iter(f"{{http://www.w3.org/2000/svg}}{tag}")

    for el in list(root.iter()):
        tag = el.tag.split("}")[-1]
        try:
            if tag == "line":
                segs.append((float(el.get("x1", 0)) * s, float(el.get("y1", 0)) * s,
                             float(el.get("x2", 0)) * s, float(el.get("y2", 0)) * s))
            elif tag == "rect":
                x, y = float(el.get("x", 0)) * s, float(el.get("y", 0)) * s
                w, h = float(el.get("width", 0)) * s, float(el.get("height", 0)) * s
                segs += [(x, y, x + w, y), (x + w, y, x + w, y + h),
                         (x + w, y + h, x, y + h), (x, y + h, x, y)]
            elif tag in ("polyline", "polygon"):
                raw = re.findall(r"[-\d.]+", el.get("points", ""))
                pts = [(float(raw[j]) * s, float(raw[j + 1]) * s) for j in range(0, len(raw) - 1, 2)]
                for j in range(len(pts) - 1):
                    segs.append((pts[j][0], pts[j][1], pts[j + 1][0], pts[j + 1][1]))
                if tag == "polygon" and len(pts) > 2:
                    segs.append((pts[-1][0], pts[-1][1], pts[0][0], pts[0][1]))
            elif tag == "path":
                d = el.get("d", "")
                tokens = re.findall(r"[MLZmlz]|[-\d.]+", d)
                cur = (0.0, 0.0); start = (0.0, 0.0); k = 0
                while k < len(tokens):
                    t = tokens[k]; k += 1
                    if t in ("M", "m"):
                        x, y = float(tokens[k]) * s, float(tokens[k + 1]) * s; k += 2
                        cur = (cur[0] + x, cur[1] + y) if t == "m" else (x, y)
                        start = cur
                    elif t in ("L", "l"):
                        x, y = float(tokens[k]) * s, float(tokens[k + 1]) * s; k += 2
                        nx, ny = (cur[0] + x, cur[1] + y) if t == "l" else (x, y)
                        segs.append((cur[0], cur[1], nx, ny)); cur = (nx, ny)
                    elif t in ("Z", "z"):
                        segs.append((cur[0], cur[1], start[0], start[1])); cur = start
        except (ValueError, IndexError, TypeError):
            pass
    return segs


# ------------------------------------------------------------------ public API
def from_dxf(text: str, wall_height: float = WALL_H, wall_thickness: float = WALL_T,
             scale: float = 0.001) -> Dict[str, Any]:
    """Parse a DXF string. scale=0.001 converts mm (default DXF unit) to metres."""
    segs = _centre(_dxf_segments(text, scale))
    objects = [b for x0, y0, x1, y1 in segs if (b := _seg_box(x0, y0, x1, y1, wall_height, wall_thickness))]
    xs = [v for s in segs for v in (s[0], s[2])]; ys = [v for s in segs for v in (s[1], s[3])]
    bbox = dict(w=round(max(xs) - min(xs), 2), h=round(max(ys) - min(ys), 2)) if xs else {}
    return {"status": "success", "source": "dxf", "segments": len(segs), "objects": objects,
            "bbox_m": bbox, "details": f"Parsed {len(segs)} wall segments → {len(objects)} scene objects."}


def from_svg(text: str, wall_height: float = WALL_H, wall_thickness: float = WALL_T,
             scale: float = 0.01) -> Dict[str, Any]:
    """Parse an SVG string. scale=0.01 converts typical SVG px (96 dpi) to metres."""
    segs = _centre(_svg_segments(text, scale))
    objects = [b for x0, y0, x1, y1 in segs if (b := _seg_box(x0, y0, x1, y1, wall_height, wall_thickness))]
    xs = [v for s in segs for v in (s[0], s[2])]; ys = [v for s in segs for v in (s[1], s[3])]
    bbox = dict(w=round(max(xs) - min(xs), 2), h=round(max(ys) - min(ys), 2)) if xs else {}
    return {"status": "success", "source": "svg", "segments": len(segs), "objects": objects,
            "bbox_m": bbox, "details": f"Parsed {len(segs)} wall segments → {len(objects)} scene objects."}


def apply(parsed: Dict[str, Any], pm, engine, clear: bool = True) -> Dict[str, Any]:
    """Apply a parsed floor plan to the live simulation."""
    from backend.models import SceneObject
    if parsed.get("status") != "success" or not parsed.get("objects"):
        return {"status": "error", "details": parsed.get("details", "No objects to place.")}
    proj = pm.get_current()
    if clear:
        proj.objects = []
    existing = {o.name for o in proj.objects}
    added = 0
    for i, o in enumerate(parsed["objects"]):
        name = f"wall_{i + 1}"
        while name in existing:
            name += "_"
        o["name"] = name
        existing.add(name)
        try:
            proj.objects.append(SceneObject(**o))
            added += 1
        except Exception as e:  # noqa: BLE001
            logger.warning("Skipping wall object: %s", e)
    pm.update_project(proj)
    engine.project = proj
    engine.rebuild_model(preserve_state=False)
    engine.play()
    return {"status": "success", "added": added, "total_objects": len(proj.objects),
            "bbox_m": parsed.get("bbox_m", {}),
            "details": f"Floor plan loaded: {added} walls placed. The rover starts at the centre."}
