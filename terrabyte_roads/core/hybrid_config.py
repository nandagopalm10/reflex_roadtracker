"""Geometry extraction modes and per-class geometry settings for the hybrid road/path output.

The model returns one centerline per detected line, with one of seven class ids.  This module decides, per class,
which geometry the hybrid builder produces from those centerlines:

* ``double``  - the road surface is measured in the imagery and its left and right edges become lines;
* ``single``  - the centerline is kept as one cleaned line;
* ``exclude`` - the class is left out of the hybrid output.

Pure Python (no QGIS import) so it can be tested anywhere.  Settings persist as one JSON value in the plugin settings.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional

MODE_ORIGINAL = "original"
MODE_DOUBLE = "double_edge"
MODE_SINGLE = "single_line"
MODE_HYBRID = "hybrid"
MODES = (
    (MODE_ORIGINAL, "Original Centerline"),
    (MODE_DOUBLE, "Double-Edge Roads"),
    (MODE_SINGLE, "Single-Line Paths"),
    (MODE_HYBRID, "Hybrid Extraction"),
)
MODE_LABELS = dict(MODES)

DOUBLE = "double"
SINGLE = "single"
EXCLUDE = "exclude"
ROLES = ((DOUBLE, "Double edge"), (SINGLE, "Single line"), (EXCLUDE, "Exclude"))
ROLE_LABELS = dict(ROLES)

LAYER_BOUNDARIES = "Road_Boundaries"
LAYER_SURFACE = "Road_Surface"
LAYER_PATHS = "Path_Centerlines"
LAYER_HYBRID = "Hybrid_Network"
LAYER_ORIGINAL = "Original_Centerlines"

SETTINGS_KEY = "hybrid/config"


@dataclass
class ClassRule:
    """Geometry for one model class.  Widths are total road widths in ground metres: ``min_w``/``max_w`` bound the
    search for the edges in the imagery, ``fallback_w`` is used only where no edge can be found (and the result is
    marked ``estimated``)."""

    role: str
    min_w: float
    max_w: float
    fallback_w: float

    def clean(self) -> "ClassRule":
        role = self.role if self.role in ROLE_LABELS else EXCLUDE
        lo = max(0.2, float(self.min_w))
        hi = max(lo + 0.5, float(self.max_w))
        fb = min(max(float(self.fallback_w), lo), hi)
        return ClassRule(role, lo, hi, fb)


# Model classes (ui.theme.LINE_PALETTE): 1 highway, 2 local road, 3 path, 4 railway, 5 waterway, 6 runway,
# 7 power line.  "Local road" covers residential, village, paved, unpaved and farm tracks; "Path" covers footpaths,
# pedestrian ways and trails: the model has no finer classes.
DEFAULT_RULES: Dict[int, ClassRule] = {
    1: ClassRule(DOUBLE, 5.0, 30.0, 10.0),
    2: ClassRule(DOUBLE, 2.5, 14.0, 6.0),
    3: ClassRule(SINGLE, 0.8, 5.0, 2.0),
    4: ClassRule(EXCLUDE, 2.0, 12.0, 4.0),
    5: ClassRule(EXCLUDE, 1.0, 60.0, 5.0),
    6: ClassRule(EXCLUDE, 15.0, 80.0, 45.0),
    7: ClassRule(EXCLUDE, 0.5, 4.0, 1.0),
}


@dataclass
class HybridConfig:
    mode: str = MODE_HYBRID
    rules: Dict[int, ClassRule] = field(default_factory=lambda: {k: ClassRule(**asdict(v)) for k, v in DEFAULT_RULES.items()})
    edge_threshold: float = 3.0      # colour distance, in robust standard deviations of the road surface, at an edge
    use_fallback: bool = True        # class-width buffer where no edge is found (labelled "estimated")
    closing_m: float = 1.0           # rounds junction corners; gaps (medians) wider than 2x this survive
    min_hole_m2: float = 25.0        # smaller holes in the surface (cars, shadows) are filled; medians stay
    max_gap_m: float = 12.0          # edge-less stretches up to this long are bridged from their neighbours
    spur_m: float = 5.0              # path branches shorter than this, with a free end, are removed
    dedupe_m: float = 1.5            # paths lying within this of a longer path for most of their length are dropped
    analysis_gsd_m: float = 0.0      # 0: the raster's own resolution (at least MIN_GSD_M)
    straight_edges: bool = True      # one width per road, edges exactly parallel to a smoothed centerline
    straighten_m: float = 1.0        # centerline wiggles smaller than this are straightened out
    shift_smooth_m: float = 6.0      # the measured road middle is smoothed over this length before straightening

    def role(self, class_id: int) -> str:
        r = self.rules.get(int(class_id))
        return r.role if r else EXCLUDE

    def classes_with(self, role: str):
        return sorted(c for c, r in self.rules.items() if r.role == role)

    def wants_roads(self) -> bool:
        return self.mode in (MODE_DOUBLE, MODE_HYBRID) and bool(self.classes_with(DOUBLE))

    def wants_paths(self) -> bool:
        return self.mode in (MODE_SINGLE, MODE_HYBRID) and bool(self.classes_with(SINGLE))

    def output_layers(self):
        if self.mode == MODE_ORIGINAL:
            return [LAYER_ORIGINAL]
        out = []
        if self.mode in (MODE_DOUBLE, MODE_HYBRID):
            out += [LAYER_BOUNDARIES, LAYER_SURFACE]
        if self.mode in (MODE_SINGLE, MODE_HYBRID):
            out.append(LAYER_PATHS)
        if self.mode == MODE_HYBRID:
            out.append(LAYER_HYBRID)
        return out

    def to_json(self) -> str:
        d = asdict(self)
        d["rules"] = {str(k): asdict(v) for k, v in self.rules.items()}
        return json.dumps(d)

    @classmethod
    def from_json(cls, text: Optional[str]) -> "HybridConfig":
        cfg = cls()
        try:
            d = json.loads(text or "{}")
        except (TypeError, ValueError):
            return cfg
        if not isinstance(d, dict):
            return cfg
        if d.get("mode") in MODE_LABELS:
            cfg.mode = d["mode"]
        for k, v in (d.get("rules") or {}).items():
            try:
                cid = int(k)
                if cid in cfg.rules and isinstance(v, dict):
                    cfg.rules[cid] = ClassRule(str(v.get("role", EXCLUDE)), float(v["min_w"]), float(v["max_w"]),
                                               float(v["fallback_w"])).clean()
            except (KeyError, TypeError, ValueError):
                continue
        for name in ("edge_threshold", "closing_m", "min_hole_m2", "max_gap_m", "spur_m", "dedupe_m", "analysis_gsd_m",
                     "straighten_m", "shift_smooth_m"):
            try:
                if name in d:
                    setattr(cfg, name, max(0.0, float(d[name])))
            except (TypeError, ValueError):
                pass
        if "use_fallback" in d:
            cfg.use_fallback = bool(d["use_fallback"])
        if "straight_edges" in d:
            cfg.straight_edges = bool(d["straight_edges"])
        return cfg


def load(settings) -> HybridConfig:
    try:
        return HybridConfig.from_json(settings._get(SETTINGS_KEY, "", str))
    except Exception:
        return HybridConfig()


def save(settings, cfg: HybridConfig) -> None:
    try:
        settings._set(SETTINGS_KEY, cfg.to_json())
    except Exception:  # nosec B110 - settings are a convenience
        pass
