"""Road geometry dialog: turn extracted centerlines into double-edge roads and single-line paths.

Opened from the review ("Road geometry…") with the review's current lines, or from the TerraByte menu with an
exported roads layer.  The user picks a Geometry Extraction Mode, the geometry each class should get, and the imagery
the road edges are measured in; the build runs as a background task (``core.hybrid_geometry``) and adds editable
layers to the map (``Road_Boundaries``, ``Road_Surface``, ``Path_Centerlines``, ``Hybrid_Network``), which can then be
written to GeoPackage, Shapefile, DGN or a QGIS project.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from qgis.core import (Qgis, QgsApplication, QgsCoordinateReferenceSystem, QgsGeometry, QgsMapLayerProxyModel,
                       QgsMessageLog, QgsProject, QgsRasterLayer, QgsVectorLayer)
from qgis.gui import QgsMapLayerComboBox
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
                                 QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton,
                                 QSizePolicy,
                                 QTableWidget, QVBoxLayout)

from ...core import hybrid_config as hc
from ...core import hybrid_export
from ...core.tasks import ManagedTask
from .. import theme

LOG_TAG = "Road Extractor"


@dataclass
class LineSource:
    """Centerlines to convert: ``lines`` (``InputLine``) in ``crs``; ``clip`` the run's area (same CRS) or None."""

    title: str
    lines: list
    crs: QgsCoordinateReferenceSystem
    clip: Optional[QgsGeometry] = None
    raster_id: str = ""
    gsd_m: float = 0.5


def source_from_session(sess, ctx=None) -> LineSource:
    from ...core.hybrid_geometry import InputLine

    lines = [InputLine(int(ln["line_id"]), int(ln["class_id"]), theme.CLASS_NAMES.get(int(ln["class_id"]), ""),
                       QgsGeometry(ln["geom"]), float(ln.get("length_m") or 0.0))
             for ln in sess.visible_lines()]
    raster_id = ""
    run = getattr(ctx, "run", None)
    img = getattr(run, "imagery", None)
    if img is not None and getattr(img, "layer_id", ""):
        raster_id = img.layer_id
    area = getattr(sess, "area_geom", None)
    return LineSource(sess.layer_name, lines, sess.crs, area if area is not None and not area.isEmpty() else None,
                      raster_id, float(getattr(sess, "gsd", 0.5) or 0.5))


def is_centerline_layer(layer) -> bool:
    return (isinstance(layer, QgsVectorLayer) and layer.isValid()
            and layer.geometryType() == Qgis.GeometryType.Line and layer.fields().indexOf("class_id") >= 0)


def source_from_layer(layer: QgsVectorLayer) -> LineSource:
    from ...core.hybrid_geometry import InputLine

    lines = []
    has_id = layer.fields().indexOf("line_id") >= 0
    for f in layer.getFeatures():
        try:
            cid = int(f["class_id"])
        except (TypeError, ValueError):
            continue
        g = f.geometry()
        if g.isNull() or g.isEmpty():
            continue
        lid = f["line_id"] if has_id else f.id()
        try:
            lid = int(lid)
        except (TypeError, ValueError):
            lid = int(f.id())
        lines.append(InputLine(lid, cid, theme.CLASS_NAMES.get(cid, f"class_{cid}"), QgsGeometry(g)))
    return LineSource(layer.name(), lines, layer.crs())


class HybridTask(ManagedTask):
    kind = "road_geometry"

    def __init__(self, builder, done):
        super().__init__("Road Extractor: road geometry")
        self.builder = builder
        self._done = done
        self.output = None

    def work(self):
        self.builder.progress = self.report
        self.builder.cancelled = self.isCanceled
        self.output = self.builder.build()
        return {"stats": self.output.stats}

    def finished(self, ok: bool) -> None:
        super().finished(ok)
        try:
            self._done(self.output if ok else None, self.record.get("error") or ("cancelled" if self.isCanceled() else ""))
        except RuntimeError:  # the dialog was closed
            pass


class RoadGeometryDialog(QDialog):
    def __init__(self, source: LineSource, settings, parent=None, tasks=None):
        super().__init__(parent)
        self.setWindowTitle("Road geometry")
        self.setObjectName("roadGeometryDialog")
        self.source, self.settings, self.tasks = source, settings, tasks
        self.cfg = hc.load(settings) if settings is not None else hc.HybridConfig()
        self.task = None
        self.layers: Dict[str, QgsVectorLayer] = {}
        self.group = None
        self.resize(680, 980)
        root = QVBoxLayout(self)

        counts: Dict[int, int] = {}
        for ln in source.lines:
            counts[ln.class_id] = counts.get(ln.class_id, 0) + 1
        head = QLabel(f"<b>{len(source.lines)}</b> centerlines from <b>{_esc(source.title)}</b>")
        root.addWidget(head)

        form = QFormLayout()
        self.mode = QComboBox()
        self.mode.setObjectName("geometryModeCombo")
        for key, text in hc.MODES:
            self.mode.addItem(text, key)
        self.mode.setCurrentIndex(max(0, self.mode.findData(self.cfg.mode)))
        self.mode.setToolTip("Original Centerline: the lines as extracted.  Double-Edge Roads: road edges and surfaces "
                             "only.  Single-Line Paths: cleaned path centerlines only.  Hybrid: both, plus a combined "
                             "network layer.")
        form.addRow("Geometry extraction mode", self.mode)
        self.raster = QgsMapLayerComboBox()
        self.raster.setObjectName("imageryCombo")
        self.raster.setFilters(QgsMapLayerProxyModel.Filter.RasterLayer)
        self.raster.setAllowEmptyLayer(True, "None: estimate widths from the class")
        lyr = QgsProject.instance().mapLayer(source.raster_id) if source.raster_id else None
        if isinstance(lyr, QgsRasterLayer):
            self.raster.setLayer(lyr)
        self.raster.setToolTip("The imagery the road edges are measured in: the raster the lines were extracted from.")
        form.addRow("Imagery for road edges", self.raster)
        root.addLayout(form)

        box = QGroupBox("Feature classes")
        bl = QVBoxLayout(box)
        self.table = QTableWidget(len(theme.CLASSES), 5)
        self.table.setObjectName("classGeometryTable")
        self.table.setHorizontalHeaderLabels(["Class (lines)", "Geometry", "Min width m", "Max width m",
                                              "Fallback width m"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.role_boxes: Dict[int, QComboBox] = {}
        self.width_boxes: Dict[int, List[QDoubleSpinBox]] = {}
        for row, (cid, _key, name, _colour) in enumerate(theme.CLASSES):
            rule = self.cfg.rules.get(cid) or hc.DEFAULT_RULES[cid]
            item = QLabel(f"  {name} ({counts.get(cid, 0)})")
            self.table.setCellWidget(row, 0, item)
            combo = QComboBox()
            for key, text in hc.ROLES:
                combo.addItem(text, key)
            combo.setCurrentIndex(max(0, combo.findData(rule.role)))
            combo.setAccessibleName(f"{name} geometry")
            self.table.setCellWidget(row, 1, combo)
            self.role_boxes[cid] = combo
            spins = []
            for col, val in ((2, rule.min_w), (3, rule.max_w), (4, rule.fallback_w)):
                sp = QDoubleSpinBox()
                sp.setRange(0.2, 150.0)
                sp.setDecimals(1)
                sp.setSingleStep(0.5)
                sp.setValue(val)
                self.table.setCellWidget(row, col, sp)
                spins.append(sp)
            self.width_boxes[cid] = spins
        self.table.resizeColumnsToContents()
        self.table.resizeRowsToContents()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        rows_h = sum(self.table.rowHeight(i) for i in range(self.table.rowCount()))
        self.table.setFixedHeight(rows_h + self.table.horizontalHeader().sizeHint().height() + 2 * self.table.frameWidth() + 2)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        bl.addWidget(self.table)
        bl.addWidget(_muted("The model's classes: Highway = highways and main roads; Local road = residential, "
                            "village, paved, unpaved and farm roads; Path = footpaths, pedestrian ways and trails. "
                            "Widths bound the edge search; the fallback width is used only where no edge can be "
                            "seen, and those edges are labelled estimated (dashed)."))
        root.addWidget(box)

        adv = QGroupBox("Edge detection")
        al = QFormLayout(adv)
        self.threshold = _spin(1.0, 10.0, self.cfg.edge_threshold, 0.25, 2)
        self.threshold.setToolTip("How different from the road surface (in robust standard deviations of its colour) "
                                  "the ground must be to count as the road's edge. Lower finds fainter edges.")
        al.addRow("Edge contrast threshold", self.threshold)
        self.closing = _spin(0.0, 10.0, self.cfg.closing_m, 0.5, 1)
        self.closing.setToolTip("Rounds junction corners. Gaps between surfaces (medians) wider than twice this stay.")
        al.addRow("Junction smoothing m", self.closing)
        self.min_hole = _spin(0.0, 1000.0, self.cfg.min_hole_m2, 5.0, 0)
        self.min_hole.setToolTip("Holes in the road surface smaller than this (cars, shadows) are filled; larger "
                                 "ones (medians, traffic islands) are kept.")
        al.addRow("Fill holes smaller than m²", self.min_hole)
        self.spur = _spin(0.0, 100.0, self.cfg.spur_m, 1.0, 1)
        self.spur.setToolTip("Path branches shorter than this with a free end are removed.")
        al.addRow("Remove path branches shorter than m", self.spur)
        self.gsd = _spin(0.0, 10.0, self.cfg.analysis_gsd_m, 0.05, 2)
        self.gsd.setSpecialValueText("Imagery resolution")
        self.gsd.setToolTip("Resolution the imagery is read at for edge detection. Imagery resolution is best; a "
                            "coarser value is faster on very large areas.")
        al.addRow("Analysis resolution m/px", self.gsd)
        self.fallback = QCheckBox("Where no edge can be seen, estimate it from the class width (labelled estimated)")
        self.fallback.setChecked(self.cfg.use_fallback)
        al.addRow(self.fallback)
        self.straight = QCheckBox("Straight, parallel edges (one width per road, smoothed to the road's middle)")
        self.straight.setChecked(self.cfg.straight_edges)
        self.straight.setToolTip("On: each road gets one width measured from the imagery and two clean edges exactly "
                                 "parallel to its centerline. Off: the edges follow the width measured at every "
                                 "point, which is closer to the pixels but uneven.")
        al.addRow(self.straight)
        root.addWidget(adv)

        row = QHBoxLayout()
        self.build_btn = QPushButton("Build road geometry")
        self.build_btn.setObjectName("buildGeometryButton")
        self.build_btn.setDefault(True)
        self.build_btn.clicked.connect(self.build)
        self.cancel_btn = QPushButton("Stop")
        self.cancel_btn.clicked.connect(self.stop)
        self.cancel_btn.setEnabled(False)
        row.addWidget(self.build_btn, 1)
        row.addWidget(self.cancel_btn)
        root.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.hide()
        root.addWidget(self.progress)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.RichText)
        self.status.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.MinimumExpanding)
        root.addWidget(self.status)

        exp = QGroupBox("Export")
        el = QFormLayout(exp)
        self.name_in = QLineEdit(_safe_name(source.title) or "roads")
        el.addRow("Name", self.name_in)
        self.fmt = QComboBox()
        self.fmt.addItems(hybrid_export.available_formats())
        el.addRow("Format", self.fmt)
        fr = QHBoxLayout()
        folder = (settings.output_dir if settings is not None else "") or os.path.expanduser("~")
        self.folder_in = QLineEdit(folder)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        fr.addWidget(self.folder_in, 1)
        fr.addWidget(browse)
        el.addRow("Save to", fr)
        self.export_btn = QPushButton("Export layers")
        self.export_btn.setObjectName("exportGeometryButton")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.export)
        el.addRow(self.export_btn)
        root.addWidget(exp)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        root.addWidget(close, 0, Qt.AlignmentFlag.AlignRight)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self._mode_changed()

    # ------------------------------------------------------------------------------------------------------- settings
    def _mode_changed(self, *_a) -> None:
        mode = self.mode.currentData()
        self.table.setEnabled(True)
        self.raster.setEnabled(mode in (hc.MODE_DOUBLE, hc.MODE_HYBRID))

    def read_config(self) -> hc.HybridConfig:
        cfg = hc.HybridConfig(mode=self.mode.currentData())
        for cid, combo in self.role_boxes.items():
            lo, hi, fb = (sp.value() for sp in self.width_boxes[cid])
            cfg.rules[cid] = hc.ClassRule(combo.currentData(), lo, hi, fb).clean()
        cfg.edge_threshold = self.threshold.value()
        cfg.closing_m = self.closing.value()
        cfg.min_hole_m2 = self.min_hole.value()
        cfg.spur_m = self.spur.value()
        cfg.analysis_gsd_m = self.gsd.value()
        cfg.use_fallback = self.fallback.isChecked()
        cfg.straight_edges = self.straight.isChecked()
        return cfg

    # ---------------------------------------------------------------------------------------------------------- build
    def build(self) -> None:
        from ...core.hybrid_geometry import HybridBuilder

        cfg = self.read_config()
        if self.settings is not None:
            hc.save(self.settings, cfg)
        if not self.source.lines:
            self._say("There are no lines to convert. Turn on some line types in the review first.", error=True)
            return
        if cfg.mode != hc.MODE_ORIGINAL and not (cfg.wants_roads() or cfg.wants_paths()):
            self._say("No class is set to the geometry this mode builds. Set a class to Double edge or Single line.",
                      error=True)
            return
        raster = self.raster.currentLayer() if cfg.wants_roads() else None
        try:
            builder = HybridBuilder(cfg, self.source.lines, self.source.crs, raster, self.source.clip,
                                    QgsProject.instance().transformContext(), self.source.gsd_m)
        except Exception as e:
            self._say(f"Couldn't start: {_esc(str(e))}", error=True)
            return
        self.cfg_used = cfg
        self.task = HybridTask(builder, self._built)
        self.task.progressChanged.connect(lambda p: self.progress.setValue(int(p)))
        self.build_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.export_btn.setEnabled(False)
        self.progress.setValue(0)
        self.progress.show()
        self._say("Measuring road edges in the imagery…" if raster is not None else "Building…")
        if self.tasks is not None:
            self.tasks.submit(self.task)
        else:
            QgsApplication.taskManager().addTask(self.task)

    def stop(self) -> None:
        if self.task is not None:
            try:
                self.task.cancel()
            except RuntimeError:
                pass

    def _built(self, res, error: str) -> None:
        self.task = None
        self.build_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress.hide()
        if res is None:
            if error == "cancelled":
                self._say("Stopped. Nothing was added to the map.")
            else:
                QgsMessageLog.logMessage(f"Road geometry failed: {error}", LOG_TAG, Qgis.MessageLevel.Warning)
                self._say(f"Road geometry failed: {_esc(error)}", error=True)
            return
        self._remove_group()
        self.layers = hybrid_export.memory_layers(res, self.source.crs)
        prj = QgsProject.instance()
        root = prj.layerTreeRoot()
        self.group = root.insertGroup(0, f"Road geometry: {self.source.title}")
        for name, vl in self.layers.items():
            prj.addMapLayer(vl, False)
            node = self.group.addLayer(vl)
            node.setItemVisibilityChecked(name in hybrid_export.SHOWN)
        parts = [f"{name}: <b>{vl.featureCount()}</b>" for name, vl in self.layers.items()]
        st = res.stats
        if "road_edges_detected_pct" in st:
            parts.append(f"edges seen in the imagery: <b>{st['road_edges_detected_pct']:.0f}%</b> "
                         f"(at {st.get('analysis_gsd_m', 0):.2f} m/px)")
        text = "Added to the map, editable. " + " · ".join(parts)
        for w in res.warnings:
            text += f"<br><span style='color:{theme.WARNING}'>{_esc(w)}</span>"
        self._say(text)
        self.export_btn.setEnabled(bool(self.layers))

    def _remove_group(self) -> None:
        if self.group is None:
            return
        prj = QgsProject.instance()
        try:
            ids = [vl.id() for vl in self.layers.values() if prj.mapLayer(vl.id()) is not None]
            prj.removeMapLayers(ids)
            parent = self.group.parent()
            if parent is not None:
                parent.removeChildNode(self.group)
        except RuntimeError:
            pass
        self.group = None
        self.layers = {}

    # --------------------------------------------------------------------------------------------------------- export
    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Save to", self.folder_in.text())
        if d:
            self.folder_in.setText(d)

    def export(self) -> None:
        prj = QgsProject.instance()
        live = {n: vl for n, vl in self.layers.items() if prj.mapLayer(vl.id()) is not None}
        if not live:
            self._say("The layers were removed from the map. Build them again to export.", error=True)
            return
        folder = self.folder_in.text().strip()
        name = _safe_name(self.name_in.text()) or "roads"
        fmt = self.fmt.currentText()
        try:
            written = hybrid_export.export(live, folder, name, fmt)
        except Exception as e:
            self._say(f"Export failed: {_esc(str(e))}", error=True)
            return
        if self.settings is not None:
            self.settings.output_dir = folder
        note = " (DGN keeps geometry only: no attribute fields)" if fmt == "DGN" else ""
        files = sorted({w.split("|")[0] for w in written})
        self._say(f"Saved {len(live)} layers{note}:<br>" + "<br>".join(_esc(f) for f in files))
        if fmt == "QGIS project":
            return
        if QMessageBox.question(self, "Road geometry", "Replace the temporary layers on the map with the saved "
                                "files?") == QMessageBox.StandardButton.Yes:
            saved = {}
            for uri in written:
                lname = uri.split("layername=")[-1] if "layername=" in uri else None
                key = lname or next((n for n in live if uri.endswith(f"_{n}{os.path.splitext(uri)[1]}")), None)
                if key is None:
                    continue
                vl = QgsVectorLayer(uri, f"{name} {key}", "ogr")
                if vl.isValid():
                    hybrid_export.style(key, vl)
                    saved[key] = vl
            if saved:
                self._remove_group()
                root = prj.layerTreeRoot()
                self.group = root.insertGroup(0, f"Road geometry: {name}")
                for key, vl in saved.items():
                    prj.addMapLayer(vl, False)
                    self.group.addLayer(vl).setItemVisibilityChecked(key in hybrid_export.SHOWN)
                self.layers = saved

    def _say(self, text: str, error: bool = False) -> None:
        colour = theme.DANGER_STRONG
        self.status.setText(f"<span style='color:{colour}'>{text}</span>" if error else text)

    def closeEvent(self, e) -> None:
        self.stop()
        super().closeEvent(e)


def _spin(lo, hi, val, step, decimals) -> QDoubleSpinBox:
    sp = QDoubleSpinBox()
    sp.setRange(lo, hi)
    sp.setDecimals(decimals)
    sp.setSingleStep(step)
    sp.setValue(val)
    return sp


def _muted(text: str) -> QLabel:
    lb = QLabel(text)
    lb.setWordWrap(True)
    lb.setStyleSheet("font-size:11px;color:palette(mid);")
    return lb


def _esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _safe_name(s: str) -> str:
    return re.sub(r"[^\w\-. ]+", "_", str(s or "")).strip(" ._")[:80]


def open_dialog(source: LineSource, settings, parent=None, tasks=None) -> RoadGeometryDialog:
    dlg = RoadGeometryDialog(source, settings, parent, tasks)
    dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    dlg.show()
    return dlg


__all__ = ["RoadGeometryDialog", "LineSource", "source_from_session", "source_from_layer", "is_centerline_layer",
           "open_dialog"]
