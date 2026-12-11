from pathlib import Path

import pypdfium2 as pdfium

root = Path(__file__).parent
pdf = pdfium.PdfDocument(root / "SET_Transition_2DJWT_updated.pdf")
for page_number in (4, 5):
    page = pdf[page_number - 1]
    image = page.render(scale=2.4).to_pil()
    image.save(root / f"updated_page_{page_number}.png", optimize=True)
