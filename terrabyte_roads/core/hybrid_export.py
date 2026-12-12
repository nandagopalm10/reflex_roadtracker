"""Turn a ``HybridResult`` into editable QGIS layers, style them, and write them to disk.

Main thread only (layers and the project).  Field names stay within 10 characters so a Shapefile keeps them whole.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

from qgis.core import (QgsCategorizedSymbolRenderer, QgsCoordinateReferenceSystem, QgsFeature, QgsField, QgsFillSymbol,
                       QgsLineSymbol, QgsProject, QgsRendererCategory, QgsSingleSymbolRenderer, QgsVectorFileWriter,
                       QgsVectorLayer)
from qgis.PyQt.QtCore import QMetaType

from . import hybrid_config as hc

I, D, S = QMetaType.Type.LongLong, QMetaType.Type.Double, QMetaType.Type.QString
SCHEMAS = {
    hc.LAYER_BOUNDARIES: ("LineString", [("edge_id", I), ("surface_id", I), ("road_id", I), ("class", S),
                                         ("class_id", I), ("side", S), ("ring", S), ("method", S), ("length_m", D)]),
    hc.LAYER_SURFACE: ("Polygon", [("surface_id", I), ("class", S), ("class_id", I), ("class_ids", S),
                                   ("road_ids", S), ("method", S), ("detect_pct", D), ("area_m2", D), ("width_m", D)]),
    hc.LAYER_PATHS: ("LineString", [("path_id", I), ("class", S), ("class_id", I), ("source_ids", S),
                                    ("length_m", D)]),
    hc.LAYER_HYBRID: ("LineString", [("feature_id", I), ("role", S), ("class", S), ("class_id", I), ("side", S),
                                     ("method", S), ("source_ids", S), ("length_m", D)]),
    hc.LAYER_ORIGINAL: ("LineString", [("line_id", I), ("class", S), ("class_id", I), ("length_m", D)]),
}
ORDER = [hc.LAYER_BOUNDARIES, hc.LAYER_PATHS, hc.LAYER_HYBRID, hc.LAYER_SURFACE, hc.LAYER_ORIGINAL]
SHOWN = {hc.LAYER_BOUNDARIES, hc.LAYER_PATHS, hc.LAYER_ORIGINAL}

EDGE_RED = "220,20,20,255"
PATH_COLOUR = "255,170,0,255"

FORMATS = {"GeoPackage": ("GPKG", ".gpkg"), "Shapefile": ("ESRI Shapefile", ".shp"), "DGN": ("DGN", ".dgn"),
           "QGIS project": ("GPKG", ".qgz")}


def available_formats() -> List[str]:
    out = []
    drivers = {d.longName: d.driverName for d in QgsVectorFileWriter.ogrDriverList()}
    names = set(drivers.values())
    for fmt, (drv, _ext) in FORMATS.items():
        if drv in names:
            out.append(fmt)
    return out


def memory_layers(res, crs: QgsCoordinateReferenceSystem, prefix: str = "") -> Dict[str, QgsVectorLayer]:
    layers = {}
    for name in ORDER:
        feats = res.layers.get(name)
        if feats is None:
            continue
        geom_type, schema = SCHEMAS[name]
        vl = QgsVectorLayer(f"{geom_type}?crs={crs.authid() or crs.toWkt()}", prefix + name, "memory")
        vl.dataProvider().addAttributes([QgsField(n, t, len=254 if t == S else 0) for n, t in schema])
        vl.updateFields()
        out = []
        for f in feats:
            q = QgsFeature(vl.fields())
            q.setGeometry(f.geom)
            q.setAttributes([f.attrs.get(n) for n, _t in schema])
            out.append(q)
        vl.dataProvider().addFeatures(out)
        vl.updateExtents()
        style(name, vl)
        vl.setCustomProperty("terrabyte_roads/hybrid", name)
        layers[name] = vl
    return layers


def _line(colour: str, width: float = 0.26, dashed: bool = False) -> QgsLineSymbol:
    props = {"line_color": colour, "line_width": str(width), "line_width_unit": "MM", "capstyle": "round",
             "joinstyle": "round"}
    if dashed:
        props.update(line_style="dash")
    return QgsLineSymbol.createSimple(props)


def style(name: str, vl: QgsVectorLayer) -> None:
    """Thin red edges (dashed where estimated) and no polygon fill: what you see is the double-edge road outline."""
    if name == hc.LAYER_BOUNDARIES:
        vl.setRenderer(QgsCategorizedSymbolRenderer("method", [
            QgsRendererCategory("detected", _line(EDGE_RED), "Detected edge"),
            QgsRendererCategory("estimated", _line(EDGE_RED, dashed=True), "Estimated edge (class width)"),
        ]))
    elif name == hc.LAYER_SURFACE:
        vl.setRenderer(QgsSingleSymbolRenderer(QgsFillSymbol.createSimple(
            {"style": "no", "outline_color": EDGE_RED, "outline_width": "0.26", "outline_width_unit": "MM"})))
    elif name == hc.LAYER_PATHS:
        vl.setRenderer(QgsSingleSymbolRenderer(_line(PATH_COLOUR, 0.3)))
    elif name == hc.LAYER_HYBRID:
        vl.setRenderer(QgsCategorizedSymbolRenderer("role", [
            QgsRendererCategory("road_edge", _line(EDGE_RED), "Road edge"),
            QgsRendererCategory("path_centerline", _line(PATH_COLOUR, 0.3), "Path centerline"),
        ]))
    else:
        try:
            from ..ui import theme

            cats = [QgsRendererCategory(cid, _line(_rgb(colour), 0.4), label) for cid, _k, label, colour in theme.CLASSES]
            vl.setRenderer(QgsCategorizedSymbolRenderer("class_id", cats))
        except Exception:
            vl.setRenderer(QgsSingleSymbolRenderer(_line("255,255,255,255", 0.4)))


def _rgb(hex_colour: str) -> str:
    h = hex_colour.lstrip("#")
    return ",".join(str(int(h[i:i + 2], 16)) for i in (0, 2, 4)) + ",255"


def _write(layer: QgsVectorLayer, path: str, driver: str, layer_name: str, append: bool) -> str:
    opts = QgsVectorFileWriter.SaveVectorOptions()
    opts.driverName = driver
    opts.fileEncoding = "UTF-8"
    opts.layerName = layer_name
    if driver == "DGN":  # DGN elements carry fixed fields only (level, colour, ...): geometry alone is written
        opts.skipAttributeCreation = True
    if append:
        opts.actionOnExistingFile = QgsVectorFileWriter.ActionOnExistingFile.CreateOrOverwriteLayer
    err, msg, new_file, new_layer = QgsVectorFileWriter.writeAsVectorFormatV3(
        layer, path, QgsProject.instance().transformContext(), opts)
    if err != QgsVectorFileWriter.WriterError.NoError:
        raise OSError(f"{layer_name}: {msg}")
    return new_file or path


def export(layers: Dict[str, QgsVectorLayer], folder: str, base: str, fmt: str) -> List[str]:
    """Write ``layers`` into ``folder``.  Returns the written sources (``path|layername=...`` for GeoPackage layers),
    in ``ORDER``.  GeoPackage: one file, one table per layer.  Shapefile and DGN: one file per layer (DGN keeps
    geometry and level only).  QGIS project: a GeoPackage plus a ``.qgz`` that opens it with these styles."""
    drv, ext = FORMATS[fmt]
    os.makedirs(folder, exist_ok=True)
    out: List[str] = []
    names = [n for n in ORDER if n in layers]
    if fmt in ("GeoPackage", "QGIS project"):
        gpkg = str(Path(folder) / f"{base}.gpkg")
        if os.path.exists(gpkg):
            os.remove(gpkg)
        for k, name in enumerate(names):
            _write(layers[name], gpkg, drv, name, append=k > 0)
            out.append(f"{gpkg}|layername={name}")
        if fmt == "QGIS project":
            qgz = str(Path(folder) / f"{base}.qgz")
            prj = QgsProject()
            prj.setCrs(next(iter(layers.values())).crs())
            for name, uri in zip(names, out):
                vl = QgsVectorLayer(uri, name, "ogr")
                vl.setRenderer(layers[name].renderer().clone())
                prj.addMapLayer(vl)
                node = prj.layerTreeRoot().findLayer(vl.id())
                if node is not None:
                    node.setItemVisibilityChecked(name in SHOWN)
            if not prj.write(qgz):
                raise OSError(f"Could not write {qgz}")
            out.insert(0, qgz)
        return out
    for name in names:
        path = str(Path(folder) / f"{base}_{name}{ext}")
        out.append(_write(layers[name], path, drv, name, append=False))
    return out
