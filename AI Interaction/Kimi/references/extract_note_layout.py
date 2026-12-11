from pathlib import Path

import pdfplumber

source = Path(__file__).with_name("defect_braiding_from_reference_subtraction_Shangqiang.pdf")
target = Path(__file__).with_name("note_layout.txt")

with pdfplumber.open(source) as pdf:
    pages = [
        f"===== PAGE {index} =====\n{page.extract_text(layout=True) or ''}"
        for index, page in enumerate(pdf.pages, start=1)
    ]

target.write_text("\n\n".join(pages), encoding="utf-8")
