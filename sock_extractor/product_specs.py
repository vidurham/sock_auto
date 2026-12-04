"""Production output sizes by product type, length and size.

Two sources, both kept in the table:

* ``"cheat sheet"``: every row of *Custom Sock Lab Cheat Sheet - Sizing, Yarn &
  Bitmaps.xlsx*, with its heel break and leg/foot course ranges.
* ``"production bitmaps"``: heights measured from the designers' finished
  bitmaps in ``finished_bit/`` where they disagree with the sheet (for example
  athletic Ankle is 230 in the real bitmaps, 216 on the sheet).

The cheat sheet is the default: every mockup is built at the sheet row for its
style, length, size and material (see ``resolve_output_size`` in core.py).
The production-bitmap rows are used only when the sheet has no row for the
sock, or when "match the mockup drawing" is chosen. In that mode the FLAT VIEW
(drawn at 1 pt = 1 px) picks the row closest to its height.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SHEET = "cheat sheet"
BITMAPS = "production bitmaps"

MEDIUM = "Adult Medium"
LARGE = "Adult Large"
SMALL = "Adult Small"
YOUTH = "Youth"
CHILD = "Child"
TODDLER = "Toddler"
SIZES = (MEDIUM, LARGE, SMALL, YOUTH, CHILD, TODDLER)


@dataclass(frozen=True)
class ProductSpec:
    product_type: str
    style: str            # the LENGTH name (kept as `style` for API compat)
    width: int
    height: int
    heel_break: int | None = None
    size: str = MEDIUM
    source: str = SHEET
    # course ranges from the sheet: (name, first, last), rows numbered from 1
    zones: tuple[tuple[str, int, int], ...] = ()
    # extra length names this row also answers to (e.g. Merino Ski OTC = "Ski")
    aliases: tuple[str, ...] = field(default=(), compare=False)

    @property
    def label(self) -> str:
        size = "" if self.size == MEDIUM else f", {self.size}"
        src = " · from production bitmaps" if self.source == BITMAPS else ""
        return f"{self.product_type} — {self.style}{size} ({self.width}×{self.height} px){src}"

    @property
    def key(self) -> str:
        """Name accepted by batch.py --size: 'Type/Length[/Size]'."""
        base = f"{self.product_type}/{self.style}"
        return base if self.size == MEDIUM else f"{base}/{self.size}"


def _S(ptype, length, w, h, heel=None, size=MEDIUM, zones=(), aliases=()):
    return ProductSpec(ptype, length, w, h, heel, size, SHEET, tuple(zones), tuple(aliases))


def _B(ptype, length, h, size=MEDIUM, w=168):
    return ProductSpec(ptype, length, w, h, None, size, BITMAPS)


CRA = "Cotton Ribbed Athletic"
PAN = "Performance Athletic Nylon"
MWH = "Merino Wool Hiking"
MWS = "Merino Wool Ski"
CDC = "Cotton Dress Casual"
MWD = "Merino Wool Dress / Flat Knit"
KCS = "Knit Compression Socks"
DTG = "DTG Printed Compression Socks"
CAF = "Cotton Ankle / Footie"
OLD = "Athletic - Cotton & Wool"   # name used before the sheet was imported

PRODUCT_SPECS: tuple[ProductSpec, ...] = (
    # ---- cheat sheet ----------------------------------------------------
    _S("Coozie / Can Cooler", "12 oz. Standard", 168, 88),
    _S(CAF, "Ankle", 168, 216, heel=20),

    _S(CRA, "Crew", 168, 402, heel=206),
    _S(CRA, "Crew", 168, 442, heel=244, size=LARGE,
       zones=(("leg", 1, 244), ("upper foot", 245, 323), ("arch", 324, 377), ("lower foot", 378, 445))),
    _S(CRA, "Crew", 168, 350, heel=184, size=SMALL),
    _S(CRA, "Crew", 168, 292, heel=144, size=YOUTH,
       zones=(("leg", 1, 125), ("upper foot", 148, 188), ("arch", 189, 223), ("lower foot", 224, 292))),
    _S(CRA, "Crew", 120, 213, heel=83, size=CHILD),
    _S(CRA, "Crew", 120, 154, heel=82, size=TODDLER),
    _S(CRA, "Mini Crew", 168, 362, heel=166),
    _S(CRA, "Mini Crew", 168, 311, heel=140, size=SMALL),
    _S(CRA, "Mini Crew", 168, 253, size=YOUTH),
    _S(CRA, "Over the Calf", 168, 632, heel=436),
    _S(CRA, "Quarter", 168, 309, heel=113, zones=(("leg", 1, 113), ("foot", 114, 310))),
    _S(CRA, "Quarter", 168, 261, heel=90, size=SMALL),
    _S(CRA, "Ski", 168, 625, heel=437),

    _S(PAN, "Ankle", 168, 216),
    _S(PAN, "Crew", 168, 402, heel=206),
    _S(PAN, "Crew", 168, 292, heel=144, size=YOUTH,
       zones=(("leg", 1, 125), ("upper foot", 148, 188), ("arch", 189, 223), ("lower foot", 224, 292))),
    _S(PAN, "Mini Crew", 168, 362, heel=166),
    _S(PAN, "Over the Calf", 168, 632, heel=436),
    _S(PAN, "Over the Calf", 168, 419, heel=273, size=YOUTH),
    _S(PAN, "Quarter", 168, 309, heel=113),
    _S(PAN, "Quarter", 168, 274, heel=118, size=SMALL,
       zones=(("leg", 1, 118), ("upper foot", 119, 179), ("arch", 179, 214), ("lower foot", 215, 274))),

    _S(MWH, "Crew", 168, 402),
    _S(MWH, "Crew", 168, 442, heel=254, size=LARGE),
    _S(MWH, "Crew", 168, 292, size=YOUTH),
    _S(MWH, "Mini Crew", 168, 362, heel=166),
    _S(MWH, "Over the Calf", 168, 550, heel=355),
    _S(MWH, "Knee High", 168, 604, heel=408),

    _S(MWS, "Over the Calf", 168, 625, aliases=("Ski",)),
    _S(MWS, "Over the Calf", 168, 329, heel=205, size=YOUTH, aliases=("Ski",),
       zones=(("upper foot", 205, 245), ("arch", 246, 280), ("lower foot", 281, 329))),

    _S(CDC, "Crew", 168, 420, heel=226),
    _S(CDC, "Crew", 168, 445, size=LARGE),
    _S(CDC, "Crew", 168, 380, heel=203, size=SMALL),
    _S(CDC, "Crew", 168, 300, heel=163, size=YOUTH),
    _S(CDC, "Crew", 120, 213, size=CHILD),
    _S(CDC, "Mini Crew", 168, 380, heel=186, zones=(("leg", 1, 186),)),
    _S(CDC, "Over the Calf", 168, 590, heel=347, zones=(("leg", 1, 347),)),

    _S(MWD, "Crew", 168, 420, heel=226),

    _S(KCS, "Over the Calf", 168, 542, heel=346),
    _S(DTG, "Over the Calf", 168, 543),

    # ---- production bitmaps (where the real bitmaps disagree with the sheet)
    _B(OLD, "Ankle", 230),            # Jarritos Ankle (sheet 216)
    _B(OLD, "Quarter", 310),          # Donovan & Bank (sheet 309; Coffman is 309)
    _B(PAN, "Mini Crew", 372),        # HCC Network (sheet 362)
    _B(OLD, "Over the Calf", 550),    # Pinnacle, ROWEL (sheet 632 for cotton/nylon)
    _B(OLD, "Knee High", 614),        # Virginia Dept. of Forestry (sheet 604)
    _B(CDC, "Mini Crew", 390),        # Comunidad (sheet 380)
    _B(CDC, "Over the Calf", 450),    # Honorlock (sheet 590)
    _B(KCS, "Over the Calf", 543),    # Integration Health (sheet 542)
    _B(PAN, "Over the Calf", 450),    # earlier verified table
    _B(PAN, "Quarter", 254),          # earlier verified table
    _B(MWD, "Crew", 413),             # earlier verified table
)

# Cuff bitmaps are separate files, not part of the body bitmap.
CUFF_SIZES: dict[str, tuple[int, int]] = {
    CDC: (168, 60),
    CRA: (168, 15),
}

# Sheet rows with no usable size yet: Coozie 16 oz. Tallboy, Cotton Dress Casual
# Over the Knee / Toddler, DTG Printed Crew (26 x 45 cm), Merino Hiking Quarter /
# Over the Knee, Merino Ski Over the Knee, Grip Socks Crew.

DEFAULT_SPEC = next(s for s in PRODUCT_SPECS if s.product_type == CRA and s.style == "Crew"
                    and s.size == MEDIUM)
DEFAULT_SPEC_INDEX = PRODUCT_SPECS.index(DEFAULT_SPEC)

# All distinct full-width production heights: used to snap a height measured
# from an image to an exact production value.
KNOWN_HEIGHTS: tuple[int, ...] = tuple(sorted({s.height for s in PRODUCT_SPECS if s.width == 168}))
# Cheat-sheet heights only: what image mockups snap to by default.
SHEET_HEIGHTS: tuple[int, ...] = tuple(sorted({s.height for s in PRODUCT_SPECS
                                               if s.width == 168 and s.source == SHEET}))


# ---------------------------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------------------------
# style class (as printed on the mockup) -> product types that belong to it
_TYPES_BY_STYLE: dict[str, tuple[str, ...]] = {
    "coozie": ("Coozie / Can Cooler",),
    "athletic": (CRA, PAN, MWH, MWS, CAF, OLD),
    "dress": (CDC, MWD),
    "compression": (KCS,),
    "dtg compression": (DTG,),
}

# product type -> materials it is knitted in (tie-break only)
_MATERIALS: dict[str, tuple[str, ...]] = {
    CRA: ("cotton",), CAF: ("cotton",), CDC: ("cotton",),
    PAN: ("nylon",), KCS: ("nylon",), DTG: ("nylon",),
    MWH: ("wool",), MWS: ("wool",), MWD: ("wool",),
    OLD: ("cotton", "wool"),
}

# material -> preferred product type, per style class (labels for derived sizes)
_PREF_TYPE: dict[str, dict[str, str]] = {
    "athletic": {"nylon": PAN, "cotton": CRA, "wool": MWH},
    "dress": {"wool": MWD, "cotton": CDC},
}


def detect_style_length(text: str) -> tuple[str | None, str | None]:
    """Parse (style_class, length) from a mockup's text layer."""
    u = (text or "").upper()
    if "COMPRESSION" in u and ("DTG" in u or "PRINTED" in u):
        style: str | None = "dtg compression"
    elif "COMPRESSION" in u:
        style = "compression"
    elif "DRESS CASUAL" in u or "FLAT KNIT" in u:
        style = "dress"
    elif "ATHLETIC" in u or "HIKING" in u or "PERFORMANCE STYLE" in u:
        style = "athletic"
    elif "COOZIE" in u or "CAN COOLER" in u:
        style = "coozie"
    else:
        style = None

    if "KNEE HIGH" in u or "KNEE-HIGH" in u:
        length: str | None = "Knee High"
    elif "OVER THE CALF" in u:
        length = "Over the Calf"
    elif "SKI" in u:
        length = "Ski"
    elif "MINI CREW" in u:
        length = "Mini Crew"
    elif "QUARTER" in u:
        length = "Quarter"
    elif "ANKLE" in u or "FOOTIE" in u:
        length = "Ankle"
    elif "CREW" in u:
        length = "Crew"
    elif "12 OZ" in u:
        length = "12 oz. Standard"
    else:
        length = None

    if style in ("compression", "dtg compression") and length is None:
        length = "Over the Calf"
    return style, length


def detect_size(text: str) -> str:
    """Wearer size from the mockup text; Adult Medium unless another is named.

    Only size phrases count (as on the cheat sheet and the template's size line),
    so a client name such as "Children's Hospital" or "Youth Soccer" is ignored.
    """
    import re

    u = re.sub(r"\s+", " ", (text or "").upper().replace("\u2019", "'"))
    if "ADULT LARGE" in u or "SHOE 12-15" in u:
        return LARGE
    if "ADULT SMALL" in u or "WOMEN'S STANDARD" in u or "SHOE 4-8" in u:
        return SMALL
    if "ADULT UNISEX" in u or "ADULT MEDIUM" in u:
        return MEDIUM
    if re.search(r"\b(US |SIZE:? )TODDLER\b|\bTODDLER (AGES|SIZE)|\bINFANT\b|AGES 2-4", u):
        return TODDLER
    if re.search(r"\b(US |SIZE:? )CHILD\b|\bCHILD (AGES|SIZE)|AGES 4-7", u):
        return CHILD
    if re.search(r"\b(US |SIZE:? )YOUTH\b|\bYOUTH (AGES|SIZE)|AGES 7-13|CALF YOUTH", u):
        return YOUTH
    return MEDIUM


def detect_material(text: str) -> str | None:
    """Best-effort material from the style line (only if a single one is named)."""
    u = (text or "").upper()
    line = ""
    for ln in u.splitlines():
        if "STYLE," in ln or "COMPRESSION SOCK" in ln:
            line = ln
            break
    src = line or u
    named = []
    if "MERINO WOOL" in src or " WOOL" in src:
        named.append("wool")
    if "NYLON" in src:
        named.append("nylon")
    if "COMBED COTTON" in src or "COTTON" in src:
        named.append("cotton")
    return named[0] if len(named) == 1 else None


def candidate_specs(style: str | None, length: str | None,
                    size: str = MEDIUM) -> list[ProductSpec]:
    """Every spec matching a detected (style, length, size), from both sources."""
    if style is None or length is None:
        return []
    types = _TYPES_BY_STYLE.get(style, ())
    return [s for s in PRODUCT_SPECS
            if s.product_type in types and s.size == size
            and (s.style == length or length in s.aliases)]


def pick_spec(cands: list[ProductSpec], prop_h: float | None = None,
              material: str | None = None) -> ProductSpec | None:
    """Choose among candidates.

    prop_h is the artwork height in px at 168 px wide. The closest shape wins;
    ties go to a type knitted in the detected material, then to the cheat sheet.
    """
    if not cands:
        return None

    def cost(s: ProductSpec):
        shape = abs(168.0 * s.height / s.width - prop_h) if prop_h is not None else 0.0
        mat = 0 if material in _MATERIALS.get(s.product_type, ()) else 1
        return (round(shape, 3), mat, 0 if s.source == SHEET else 1)

    return min(cands, key=cost)


def sheet_specs(style: str | None, length: str | None, size: str = MEDIUM,
                material: str | None = None) -> list[ProductSpec]:
    """Cheat-sheet rows for this sock, narrowed to the detected material."""
    rows = [c for c in candidate_specs(style, length, size) if c.source == SHEET]
    if material is not None:
        rows = [c for c in rows if material in _MATERIALS.get(c.product_type, ())] or rows
    return rows


def snap_height(h: float, tol_frac: float = 0.04, sheet_only: bool = True) -> int | None:
    """Snap a derived height to the nearest production height within tol
    (cheat-sheet heights only, unless sheet_only is False)."""
    heights = SHEET_HEIGHTS if sheet_only else KNOWN_HEIGHTS
    if not heights:
        return None
    nearest = min(heights, key=lambda k: abs(k - h))
    return nearest if abs(nearest - h) <= tol_frac * h else None


def resolve_spec(style: str | None, length: str | None,
                 material: str | None = None, size: str = MEDIUM) -> ProductSpec | None:
    """Pick a spec from text alone (no artwork geometry).

    Returns None when candidates have different heights and the material does
    not narrow them to one height, so the caller can use the artwork instead."""
    cands = candidate_specs(style, length, size)
    if not cands:
        return None
    if material is not None:
        narrowed = [c for c in cands if material in _MATERIALS.get(c.product_type, ())]
        cands = narrowed or cands
    sheet = [c for c in cands if c.source == SHEET] or cands
    if len({(c.width, c.height) for c in sheet}) == 1:
        return pick_spec(sheet, material=material)
    return None


def find_spec(name: str) -> ProductSpec:
    """Look up 'Type/Length[/Size]' (case-insensitive). Raises KeyError."""
    import re

    def norm(x: str) -> str:
        return re.sub(r"\s*/\s*", "/", x.strip().lower())

    want = norm(name)
    for s in PRODUCT_SPECS:
        if norm(s.key) == want:
            return s
    # names from before the sheet was imported
    old = norm(OLD) + "/"
    if want.startswith(old):
        return find_spec(CRA + "/" + name.split("/", 1)[1])
    raise KeyError(name)
