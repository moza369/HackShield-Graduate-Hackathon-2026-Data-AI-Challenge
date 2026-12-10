"""Image agent: format, dimensions and basic quality of each photo. No damage judgement.

This version has NO validated damage model (both local vision-language models
we tested inverted damage presence on simple renders, see MIATECH.md). So each
image evidence states explicitly:

    visual_status      "not_analysed"  usable image, content not interpreted
                       "unusable"      fails a quality check -> error_state low_quality
    damage_assessment  "not_performed" (always, in this version)

It never carries ``damage_present`` or ``severity``, so it can never support an
``image_damage`` conclusion: an unanalysed photo is not confirmation that the
declared damage exists.

Quality checks (raster images; Pillow only; sanity thresholds, not a calibrated
quality model):

    too_small    shortest side < 200 px
    too_dark     mean luminance < 20 / 255
    overexposed  mean luminance > 245 / 255
    low_detail   edge-map variance < 4 (blank or near-uniform picture)

SVG files are vector illustrations: dimensions are read from the markup, raster
quality checks do not apply (``quality_status = "not_measured_vector"``), and
their <title>/<desc>/<text> content is never read.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from ..attachments import AttachmentCheck
from ..errors import ErrorState
from ..ingest import Claim, slug
from ..schemas import Evidence, SourceType

MIN_SIDE_PX = 200
DARK_MAX = 20.0
BRIGHT_MIN = 245.0
LOW_DETAIL_MAX = 4.0
NO_MODEL = "none: no validated damage model in this version"


def raster_quality(path: Path) -> dict:
    from PIL import Image, ImageFilter, ImageStat

    with Image.open(path) as im:
        fmt = (im.format or path.suffix.lstrip(".")).upper()
        w, h = im.size
        gray = im.convert("L")
        # downscale large photos for a stable, fast measurement
        if max(w, h) > 1024:
            gray.thumbnail((1024, 1024))
        luminance = ImageStat.Stat(gray).mean[0]
        edges = gray.filter(ImageFilter.FIND_EDGES)
        # PIL leaves the 1-px border unfiltered (original pixel values): drop it before measuring
        gw, gh = edges.size
        if gw > 2 and gh > 2:
            edges = edges.crop((1, 1, gw - 1, gh - 1))
        edge_var = ImageStat.Stat(edges).var[0]
    if min(w, h) < MIN_SIDE_PX:
        status = "too_small"
    elif luminance < DARK_MAX:
        status = "too_dark"
    elif luminance > BRIGHT_MIN:
        status = "overexposed"
    elif edge_var < LOW_DETAIL_MAX:
        status = "low_detail"
    else:
        status = "ok"
    return {"image_format": fmt, "width": w, "height": h, "quality_status": status,
            "mean_luminance": round(luminance, 1), "edge_variance": round(edge_var, 1)}


def _svg_size(path: Path) -> tuple[Optional[float], Optional[float]]:
    from defusedxml import ElementTree as SafeET

    root = SafeET.parse(str(path)).getroot()
    num = lambda v: float(m.group(0)) if v and (m := re.match(r"[\d.]+", v)) else None
    w, h = num(root.get("width")), num(root.get("height"))
    if (w is None or h is None) and root.get("viewBox"):
        parts = re.split(r"[\s,]+", root.get("viewBox").strip())
        if len(parts) == 4:
            w, h = num(parts[2]), num(parts[3])
    return w, h


def analyse(check: AttachmentCheck, eid: str) -> Evidence:
    att = check.attachment
    name = Path(att.declared_path).name
    if att.path.suffix.lower() == ".svg":
        w, h = _svg_size(att.path)
        attrs = {"image_format": "SVG", "width": w, "height": h, "quality_status": "not_measured_vector"}
    else:
        attrs = raster_quality(att.path)
    usable = attrs["quality_status"] in ("ok", "not_measured_vector")
    attrs.update(visual_status="not_analysed" if usable else "unusable",
                 damage_assessment="not_performed", visual_analysis=NO_MODEL)
    size = f"{attrs['width']:g}x{attrs['height']:g}" if attrs.get("width") and attrs.get("height") else "taille inconnue"
    if usable:
        text = (f"La photo {name} ({attrs['image_format']}, {size}) est exploitable mais son contenu n'a pas ete analyse : "
                "elle ne confirme ni n'infirme le dommage declare.")
        conf = 1.0
    else:
        attrs["error_state"] = ErrorState.LOW_QUALITY.value
        text = f"La photo {name} ({attrs['image_format']}, {size}) est inexploitable : {attrs['quality_status']}."
        conf = 1.0
    return Evidence(evidence_id=eid, source_type=SourceType.IMAGE, source_ref=name, claim=text,
                    confidence=conf, attributes={"document": name, **attrs})


def run(claim: Claim, checks: list[AttachmentCheck]) -> list[Evidence]:
    out, used = [], set()
    for chk in checks:
        if chk.attachment.kind != "image" or chk.status != "ok":
            continue
        base = f"ev-image-{slug(Path(chk.attachment.declared_path).stem)}"
        eid, n = base, 2
        while eid in used:
            eid, n = f"{base}-{n}", n + 1
        used.add(eid)
        out.append(analyse(chk, eid))
    return out
