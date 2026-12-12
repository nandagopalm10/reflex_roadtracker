"""Build a QGIS plugin repository in qgis-repo/: the plugin zip and the plugins.xml that describes it.

QGIS can install and update the plugin from this folder once it is on GitHub (public repository):
Plugins > Manage and Install Plugins > Settings > Add, with the URL of qgis-repo/plugins.xml on
raw.githubusercontent.com (printed at the end).

    python tools/make_qgis_repo.py [--base-url URL]

``--base-url`` is where the qgis-repo folder is served; by default the raw GitHub address of the main branch of the
``origin`` remote.  Run it after changing the plugin's version in metadata.txt, then commit qgis-repo/ and push."""
from __future__ import annotations

import argparse
import configparser
import re
import shutil
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
PLUGIN = "terrabyte_roads"
REPO_DIR = ROOT / "qgis-repo"


def metadata() -> configparser.SectionProxy:
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(ROOT / PLUGIN / "metadata.txt", encoding="utf-8")
    return cp["general"]


def default_base_url() -> str:
    url = subprocess.run(["git", "remote", "get-url", "origin"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.strip()
    m = re.search(r"github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?$", url)
    if not m:
        sys.exit(f"origin is not a GitHub remote ({url}); pass --base-url")
    return f"https://raw.githubusercontent.com/{m.group(1)}/{m.group(2)}/main/qgis-repo"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="")
    base = (ap.parse_args().base_url or default_base_url()).rstrip("/")
    md = metadata()
    version = md["version"].strip()
    zip_name = f"{PLUGIN}-{version}.zip"

    subprocess.run([sys.executable, str(ROOT / "tools" / "build_plugin_zip.py")], cwd=ROOT, check=True)
    REPO_DIR.mkdir(exist_ok=True)
    for old in REPO_DIR.glob(f"{PLUGIN}-*.zip"):
        old.unlink()
    shutil.copy2(ROOT / "dist" / zip_name, REPO_DIR / zip_name)
    shutil.copy2(ROOT / PLUGIN / md.get("icon", "icon.png").strip(), REPO_DIR / "icon.png")

    def tag(name: str, value: str) -> str:
        return f"    <{name}>{escape(value)}</{name}>"

    first_line = md.get("changelog", "").strip().splitlines()[0] if md.get("changelog", "").strip() else ""
    xml = "\n".join([
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<plugins>",
        f'  <pyqgis_plugin name="{escape(md["name"].strip())}" version="{escape(version)}" plugin_id="{PLUGIN}">',
        tag("description", md.get("description", "").strip()),
        tag("about", md.get("about", "").strip()),
        tag("version", version),
        tag("qgis_minimum_version", md.get("qgisMinimumVersion", "3.0").strip()),
        tag("qgis_maximum_version", md.get("qgisMaximumVersion", "3.99").strip()),
        tag("homepage", md.get("homepage", "").strip()),
        tag("file_name", zip_name),
        tag("icon", f"{base}/icon.png"),
        tag("author_name", md.get("author", "").strip()),
        tag("download_url", f"{base}/{zip_name}"),
        tag("uploaded_by", md.get("author", "").strip()),
        tag("experimental", md.get("experimental", "False").strip()),
        tag("deprecated", md.get("deprecated", "False").strip()),
        tag("tracker", md.get("tracker", "").strip()),
        tag("repository", md.get("repository", "").strip()),
        tag("tags", md.get("tags", "").strip()),
        tag("changelog", first_line),
        "  </pyqgis_plugin>",
        "</plugins>",
        "",
    ])
    (REPO_DIR / "plugins.xml").write_text(xml, encoding="utf-8")
    print(f"qgis-repo/ ready: {zip_name} and plugins.xml")
    print(f"Repository URL for QGIS: {base}/plugins.xml")


if __name__ == "__main__":
    main()
