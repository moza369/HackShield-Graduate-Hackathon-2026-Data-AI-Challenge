import copy
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_FILE = ROOT / "contracts" / "evidence-store.schema.json"
SAMPLE_STORE_FILE = ROOT / "data" / "sample-claim" / "expected-evidence-store.json"
CONTRACT_FILE = ROOT / "data" / "synthetic-dataset" / "contracts" / "auto-policy-synthetic.md"


@pytest.fixture(scope="session")
def official_schema() -> dict:
    return json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))


@pytest.fixture
def sample_store_data() -> dict:
    """The organisers' sample EvidenceStore, as raw JSON (fresh copy per test)."""
    return copy.deepcopy(json.loads(SAMPLE_STORE_FILE.read_text(encoding="utf-8")))


@pytest.fixture(scope="session")
def clause_ids() -> set:
    """Clause ids actually present in the synthetic contract (C-01..C-05)."""
    text = CONTRACT_FILE.read_text(encoding="utf-8")
    return set(re.findall(r"^## Clause (C-\d+)", text, flags=re.MULTILINE))


DATA_DIR = ROOT / "data"
CLAIMS_FILE = DATA_DIR / "synthetic-dataset" / "claims.json"
SAMPLE_CLAIM_FILE = DATA_DIR / "sample-claim" / "claim.json"
POLICIES_FILE = DATA_DIR / "synthetic-dataset" / "policies.json"


@pytest.fixture
def kit(tmp_path):
    """A disposable copy of the kit's data/ folder (same layout), for tests
    that delete, corrupt or add files. The real data/ is never touched."""
    import shutil

    dst = tmp_path / "data"
    shutil.copytree(DATA_DIR / "synthetic-dataset", dst / "synthetic-dataset")
    shutil.copytree(DATA_DIR / "sample-claim", dst / "sample-claim")
    return dst


def write_claims(kit_dir, claims):
    path = kit_dir / "synthetic-dataset" / "claims.json"
    path.write_text(json.dumps(claims, indent=2), encoding="utf-8")
    return path


def official_claims():
    return json.loads(CLAIMS_FILE.read_text(encoding="utf-8"))


def make_pdf(path, lines):
    """Minimal valid one-page PDF with a Helvetica text layer (no dependency)."""
    def esc(s):
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    ops = ["BT", "/F1 11 Tf", "14 TL", "50 780 Td"]
    for i, line in enumerate(lines):
        ops.append(f"({esc(line)}) Tj" if i == 0 else f"T* ({esc(line)}) Tj")
    ops.append("ET")
    stream = "\n".join(ops).encode("latin-1")
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for n, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    Path(path).write_bytes(bytes(out))
    return Path(path)


def make_png(path, size=(320, 240)):
    """A usable synthetic photo: coloured background with stripes (real detail)."""
    from PIL import Image, ImageDraw

    im = Image.new("RGB", size, (200, 30, 30))
    draw = ImageDraw.Draw(im)
    for x in range(0, size[0], 12):
        draw.line([(x, 0), (x, size[1])], fill=(90, 90, 160), width=3)
    im.save(path, format="PNG")
    return Path(path)


FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def make_scanned_pdf(path, pages, size=(1240, 1754), font_size=34):
    """A PDF made only of page images (no text layer), like a scan. ``pages`` is a
    list of pages, each a list of text lines drawn on a white A4-shaped image."""
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(FONT, font_size) if Path(FONT).is_file() else ImageFont.load_default()
    images = []
    for lines in pages:
        im = Image.new("RGB", size, "white")
        draw = ImageDraw.Draw(im)
        for i, line in enumerate(lines):
            draw.text((90, 120 + i * int(font_size * 1.8)), line, fill="black", font=font)
        images.append(im)
    images[0].save(path, "PDF", resolution=150, save_all=True, append_images=images[1:])
    return Path(path)
