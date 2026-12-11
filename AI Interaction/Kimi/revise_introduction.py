from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".pdf_tools"))

import fitz
import matplotlib
from pypdf import PdfReader, PdfWriter
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

SOURCE = ROOT / "SET_Transition_2DJWT.pdf"
REDACTED = ROOT / ".introduction_redacted.pdf"
OVERLAY = ROOT / ".introduction_overlay.pdf"
OUTPUT = ROOT / "SET_Transition_2DJWT_revised.pdf"

PARAGRAPHS = [
    (
        "A central challenge is to connect topological arguments, often formulated in effective "
        "theory, to microscopically defined quantities. Extracting the total quantum dimension "
        "from topological entanglement entropy [6,7] is a classic example: careful constructions are "
        "needed to eliminate spurious lattice contributions. Anyon statistics poses an analogous "
        "problem. Adiabatic cycles offer a natural microscopic route to braiding phases, but "
        "generic cycles also accumulate nonuniversal geometric phases, so the total Berry phase "
        "need not be topological."
    ),
    (
        "Here, we address this challenge for Abelian vortex braiding in invertible fermionic "
        "systems using the many-body Berry phase. We develop two complementary methods: a "
        "symmetry-constrained adiabatic path, which quantizes the Berry phase, and reference-path "
        "subtraction, which removes nonuniversal contributions with minimal restrictions on the "
        "cycle. Both yield well-quantized phases consistent with the expected vortex braiding "
        "statistics. We demonstrate the calculation in a free-fermion lattice model with tunable "
        "Majorana Chern number and extend it to partially Gutzwiller-projected states, obtaining "
        "the same quantized values along the designed adiabatic paths."
    ),
    (
        "A separate issue is interpreting vortex statistics without U(1) charge conservation, "
        "when only fermion parity remains. We show that the braiding phase can be understood as "
        "fermion-parity fractionalization, suggesting that at "
        "<font name='STIXItalic'>ν</font><sub>M</sub> = 2 the "
        "<font name='STIXItalic'>π</font>-vortices carry <font name='STIX'>“</font>half"
        "<font name='STIX'>”</font> fermion parity, analogous "
        "to the half U(1) charge of <font name='STIXItalic'>π</font>-vortices in integer "
        "quantum Hall states. Our bilayer construction makes this notion precise without U(1) "
        "symmetry: after gauging only total fermion parity, nontrivial defect fusion rules imply "
        "fractionalized Z<sub>2</sub> charges for the <font name='STIXItalic'>e</font> and "
        "<font name='STIXItalic'>m</font> anyons. The symmetry-enrichment data thereby provide a "
        "sharp physical interpretation of half parity."
    ),
]


def register_fonts():
    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("CMR10", str(font_dir / "cmr10.ttf")))
    pdfmetrics.registerFont(TTFont("STIX", str(font_dir / "STIXGeneral.ttf")))
    pdfmetrics.registerFont(TTFont("STIXItalic", str(font_dir / "STIXGeneralItalic.ttf")))


def redact_old_introduction():
    doc = fitz.open(SOURCE)
    page = doc[1]
    # Remove the previous results overview and the inserted advisory notes only.
    page.add_redact_annot(fitz.Rect(52, 132, 302, 581), fill=(1, 1, 1))
    page.apply_redactions()
    doc.save(REDACTED, garbage=4, deflate=True)
    doc.close()


def make_overlay():
    register_fonts()
    page_width, page_height = 612, 792
    c = canvas.Canvas(str(OVERLAY), pagesize=(page_width, page_height))
    style = ParagraphStyle(
        "REVTeXBody",
        fontName="CMR10",
        fontSize=9.9626,
        leading=11.457,
        firstLineIndent=10,
        alignment=TA_JUSTIFY,
        textColor="black",
        splitLongWords=False,
        allowWidows=1,
        allowOrphans=1,
    )
    x = 54.0
    width = 245.1
    y_top = 136.615
    for index, text in enumerate(PARAGRAPHS, start=1):
        p = Paragraph(text, style)
        _, height = p.wrap(width, 1000)
        p.drawOn(c, x, page_height - y_top - height)
        line_count = len(p.blPara.lines)
        print(f"paragraph {index}: {line_count} lines, height={height:.3f}, top={y_top:.3f}")
        y_top += height + 0.96
    print(f"final text top coordinate: {y_top:.3f}")
    if y_top > 581:
        raise RuntimeError("Revised introduction exceeds the available column space")
    c.save()


def merge_overlay():
    base = PdfReader(REDACTED)
    overlay = PdfReader(OVERLAY)
    base.pages[1].merge_page(overlay.pages[0])
    writer = PdfWriter()
    writer.append(base)
    if base.metadata:
        writer.add_metadata({k: str(v) for k, v in base.metadata.items() if v is not None})
    with OUTPUT.open("wb") as handle:
        writer.write(handle)


if __name__ == "__main__":
    redact_old_introduction()
    make_overlay()
    merge_overlay()
    print(OUTPUT)
