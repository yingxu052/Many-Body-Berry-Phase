from pathlib import Path

import pypdfium2 as pdfium

root = Path(__file__).parent
pdf = pdfium.PdfDocument(root / "defect_braiding_from_reference_subtraction_Shangqiang.pdf")
page = pdf[2]
image = page.render(scale=2.0).to_pil()
image.save(root / "note_page_3.png", optimize=True)
