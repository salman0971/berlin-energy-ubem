"""Step 1 - Download all raw layers from Berlin's open-data WFS services.

Run from the repo root:
    pixi run python download_data.py            # downloads what is missing
    pixi run python download_data.py --force    # re-downloads everything

Writes:
    data/raw/<layer>.gpkg       one GeoPackage per layer, EPSG:25833
    data/raw/manifest.json      URL, download time, feature count, sha256 per layer

Every layer is requested in EPSG:25833 directly from the server.
Large layers are fetched in pages; finished pages are kept in data/raw/_parts/
so an interrupted run resumes where it stopped.
"""
import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import requests
from osgeo import gdal, ogr

gdal.UseExceptions()

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PARTS = RAW / "_parts"
MANIFEST = RAW / "manifest.json"

WFS = "https://gdi.berlin.de/services/wfs"
CRS = "EPSG:25833"
PAGE_SIZE = 100_000

# name -> (service, typeName, sort key used for stable paging)
LAYERS = {
    "buildings":        ("ua_gebaeudehoehen", "ua_gebaeudehoehen:gebaeudehoehen", "gisid"),
    "electricity":      ("ua_stromverbrauch", "ua_stromverbrauch:a_verbrauchstromblock", "blknr"),
    "gas":              ("ua_gas", "ua_gas:a_sp08_10_3verbrauchgasblock", "blknr"),
    "district_heating": ("ua_fernwaerme", "ua_fernwaerme:a_verbrauchfwblock", "blknr"),
    "population":       ("ua_einwohnerdichte_2023", "ua_einwohnerdichte_2023:einwohnerdichte2023", "schluessel"),
    "building_age":     ("ua_gebaeudealter", "ua_gebaeudealter:ua_gebaeudealter_baualter", "schluessel"),
    # official totals per district, for the district check
    "gas_districts":    ("ua_gas", "ua_gas:b_sp08_10_3verbrauchgasbez", "id_bezirk"),
    "dh_districts":     ("ua_fernwaerme", "ua_fernwaerme:b_verbrauchfwbez", "id_bezirk"),
    # municipal heat plan, status-quo analysis
    "heat_sources":     ("waermeplanung", "waermeplanung:bc_endenergie_hauptquelle", "blocknr"),
    "heat_density":     ("waermeplanung", "waermeplanung:ba_waermeverbrauchsdichte", "blocknr"),
    "heat_networks":    ("waermeplanung", "waermeplanung:ae_waermeversorgungsgeb_2025", "schl5"),
    "heat_local":       ("waermeplanung", "waermeplanung:bu_nahwaermenetz", "schl5"),
}


def get(url, params, retries=4, timeout=900):
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if attempt == retries:
                raise
            wait = 10 * attempt
            print(f"    request failed ({e}); retry {attempt}/{retries - 1} in {wait}s")
            time.sleep(wait)


def base_params(type_name):
    return {"service": "WFS", "version": "2.0.0", "request": "GetFeature",
            "typeNames": type_name, "srsName": CRS}


def count_features(service, type_name):
    r = get(f"{WFS}/{service}", {**base_params(type_name), "resultType": "hits"}, timeout=120)
    marker = 'numberMatched="'
    start = r.text.index(marker) + len(marker)
    return int(r.text[start:r.text.index('"', start)])


def gpkg_count(path):
    ds = ogr.Open(str(path))
    n = ds.GetLayer(0).GetFeatureCount()
    ds = None
    return n


def download_parts(name, service, type_name, sort_key, total):
    part_dir = PARTS / name
    part_dir.mkdir(parents=True, exist_ok=True)
    pages = range(0, total, PAGE_SIZE)
    for i, start in enumerate(pages):
        part = part_dir / f"part_{i:03d}.gpkg"
        expected = min(PAGE_SIZE, total - start)
        if part.exists() and gpkg_count(part) == expected:
            print(f"    page {i + 1}/{len(pages)} already downloaded")
            continue
        print(f"    page {i + 1}/{len(pages)}: features {start}-{start + expected - 1}")
        params = {**base_params(type_name), "outputFormat": "geopackage",
                  "count": PAGE_SIZE, "startIndex": start, "sortBy": sort_key}
        r = get(f"{WFS}/{service}", params)
        tmp = part.with_suffix(".tmp.gpkg")
        tmp.write_bytes(r.content)
        got = gpkg_count(tmp)
        if got != expected:
            sys.exit(f"    ERROR: page {i} returned {got} features, expected {expected}")
        tmp.replace(part)
    return sorted(part_dir.glob("part_*.gpkg"))


def merge_parts(parts, out, name):
    if out.exists():
        out.unlink()
    for i, part in enumerate(parts):
        gdal.VectorTranslate(str(out), str(part), format="GPKG", layerName=name,
                             accessMode=None if i == 0 else "append")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="re-download layers that already exist")
    ap.add_argument("--only", nargs="+", choices=LAYERS, help="download only these layers")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}

    for name in args.only or LAYERS:
        service, type_name, sort_key = LAYERS[name]
        out = RAW / f"{name}.gpkg"
        current = manifest.get(name, {}).get("typeName") == type_name
        if out.exists() and current and not args.force:
            print(f"[{name}] already downloaded ({manifest[name]['features']} features), skipping")
            continue
        if (args.force or (name in manifest and not current)) and (PARTS / name).exists():
            shutil.rmtree(PARTS / name)

        print(f"[{name}] {type_name}")
        total = count_features(service, type_name)
        print(f"    server reports {total} features")
        parts = download_parts(name, service, type_name, sort_key, total)
        merge_parts(parts, out, name)
        n = gpkg_count(out)
        if n != total:
            sys.exit(f"    ERROR: merged file has {n} features, server reports {total}")
        shutil.rmtree(PARTS / name)

        manifest[name] = {
            "url": f"{WFS}/{service}",
            "typeName": type_name,
            "crs": CRS,
            "downloaded_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "features": n,
            "file": out.relative_to(ROOT).as_posix(),
            "sha256": sha256(out),
        }
        MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        print(f"    saved {out.relative_to(ROOT)} ({n} features)")

    if PARTS.exists() and not any(PARTS.iterdir()):
        PARTS.rmdir()
    print("done")


if __name__ == "__main__":
    main()
