# TerraByte Road Extractor for QGIS

A QGIS plugin that draws roads, rail, waterways and power lines from your imagery. It finds seven line types
(highway, local road, path, railway, waterway, runway and power line) in an aerial or satellite raster you already
have in QGIS and adds them to the map as lines you can review and export.

## Requirements

- QGIS 3.44, or QGIS 4.2 or later.
- A TerraByte account.
- An internet connection. The imagery inside the rectangle you draw is uploaded to TerraByte's cloud service to run
  the model and is not kept.

## Install

- From the QGIS plugin repository, once the plugin is listed there: **Plugins > Manage and Install Plugins**, then
  search for TerraByte Road Extractor.
- Or build the ZIP yourself with `python tools/build_plugin_zip.py` (it is written to `dist/`), then in QGIS use
  **Plugins > Manage and Install Plugins > Install from ZIP**.

### Install from this GitHub repository (with updates)

This repository is also a QGIS plugin repository: `qgis-repo/` holds the built plugin and a `plugins.xml` that
describes it.

1. In QGIS, open **Plugins > Manage and Install Plugins > Settings**, and under *Plugin Repositories* select **Add…**.
2. Name: `Reflex roadtracker`. URL:
   `https://raw.githubusercontent.com/nandagopalm10/reflex_roadtracker/main/qgis-repo/plugins.xml`. Select **OK**,
   then **Reload all repositories**.
3. Open **All** (or **Not installed**), search for **TerraByte Road Extractor**, and select **Install Plugin**.

QGIS checks the repository when it starts and offers each new version under **Upgradeable**.

To publish a new version: raise `version` in `terrabyte_roads/metadata.txt`, run `python tools/make_qgis_repo.py`,
then commit `qgis-repo/` and push.

GitHub's **Code > Download ZIP** is not a plugin ZIP: it holds the whole repository, with the plugin one folder too
deep, so QGIS can't install it.

## Use

1. Open Road Extractor from the QGIS toolbar and sign in with your TerraByte account.
2. Select a raster and choose the extraction resolution.
3. Draw a rectangle on the map or select **Use whole image**. The panel shows the tile count before you start.
4. Select **Extract lines**. When the run finishes, review the results in the same panel. Choose the line types to keep and delete individual lines as needed.
5. To join lines across tile boundaries, compare **Original** and **Stitched**, choose a gap distance, and select **Stitch**. You can also apply the previewed joins in the export dialog.
6. Export to GeoPackage, GeoJSON, or Shapefile. The dialog shows the line count and total length for the selected stitching option. Each feature includes `class`, `class_id`, and `length_m`.

## Road geometry: double-edge roads and single-line paths

The model returns centerlines. **Road geometry** turns them into the geometry each line type needs: roads become their
real left and right edges, traced in your imagery, and paths stay single centerlines.

Open it from the review (**Road geometry…** card) to use the lines you kept, or select an exported roads layer (any
line layer with a `class_id` field) and choose **TerraByte > Road geometry from a roads layer…**.

1. **Geometry extraction mode**: *Original Centerline* (the lines as extracted), *Double-Edge Roads*, *Single-Line
   Paths* or *Hybrid Extraction* (both, plus a combined network).
2. **Feature classes**: set each line type to *Double edge*, *Single line* or *Exclude*. The defaults are Highway and
   Local road set to double edge, Path set to single line, and the rest excluded. The model's classes are coarse:
   *Highway* covers highways and main roads. *Local road* covers residential, village, paved, unpaved and
   farm roads. *Path* covers footpaths, pedestrian ways and trails. The minimum and maximum widths limit how far out the
   edge search goes. The fallback width is used only where no edge can be seen.
3. **Imagery for road edges**: the raster the lines came from. It is selected automatically when you start from the
   review.
4. **Build road geometry** adds editable layers in a *Road geometry* group:
   - `Road_Boundaries`: road edge lines. Fields: `side` (left/right of the centerline's direction), `ring`
     (outer, or inner for medians and islands), `method` (detected, or estimated), `road_id`, `class`, `class_id` and
     `length_m`. Drawn as thin red lines, dashed where estimated.
   - `Road_Surface`: road surface polygons. Fields: `class_ids`, `road_ids`, `method`, `detect_pct`, `area_m2` and
     `width_m`. Drawn with no fill.
   - `Path_Centerlines`: cleaned single-line paths. Fields: `source_ids` (the original line ids) and `length_m`.
   - `Hybrid_Network`: road edges and path centerlines in one layer, with a `role` field.
5. **Export** writes the layers to a GeoPackage, Shapefiles, DGN files (geometry only) or a QGIS project
   (`.qgz` plus a GeoPackage, with the styles).

How the edges are found: each road centerline is sampled every 1 to 2 pixels. Across the line, the road's own colour
is learnt from the pixels on the centerline over about 20 m of road. Each side's edge is where the ground stops
matching that colour. Short stretches with no visible edge (cars, shadows, junctions) are bridged from their
neighbours. Long ones get the class's fallback width and are labelled `estimated`. All road strips are merged, so
surfaces join at junctions without internal lines. Holes smaller than the set size are filled, and medians and islands
are kept. Large images are processed in 1024 px chunks with overlapping margins, so chunk edges don't show.

**Straight, parallel edges** (on by default, under *Edge detection* in the dialog): each road gets one width, the
median of the widths measured along it. Its centerline is smoothed, moved onto the road's measured middle, and turned
into exact straight segments wherever it runs straight. Both edges then run at that width either side of it, so they
are clean parallel lines. Turn it off to have the edges follow the width measured at every point instead.

The cloud service address can be overridden with the `TERRABYTE_ROADS_CLOUD_URL` environment variable or the
`terrabyte_roads/cloud/base_url` plugin setting.

## Issues

Report problems at https://github.com/TerraByteAI/qgis-TerraByte-plugin/issues.

## Licence

Copyright (C) 2026 TerraByte. Licensed under the GNU Affero General Public License v3.0 only (AGPL-3.0-only), see
[LICENSE](LICENSE).

The TerraByte name and the logo files (`terrabyte_roads/icon.png`, `terrabyte_roads/resources/brand/terrabyte.svg`)
are trademarks of TerraByte and are not licensed under the AGPL. The bundled fonts, Inter Tight and IBM Plex Mono,
are licensed under the SIL Open Font License 1.1. See [NOTICE](NOTICE) for details.
