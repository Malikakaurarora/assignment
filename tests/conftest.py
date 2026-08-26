from __future__ import annotations

import pytest
from fpdf import FPDF

PAGE_1_TEXT = (
    "OneRx is a pharmacy benefits platform. The system processes prescription "
    "claims in real time. Customer support is available Monday through Friday, "
    "from 9am to 6pm Eastern time."
)

PAGE_2_TEXT = (
    "The refund policy allows returns within 30 days of purchase for unopened "
    "medication only. For assistance with a return, contact support at "
    "support@example.com."
)


@pytest.fixture
def sample_pdf_bytes() -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in (PAGE_1_TEXT, PAGE_2_TEXT):
        pdf.add_page()
        pdf.multi_cell(0, 10, text)
    return bytes(pdf.output())
