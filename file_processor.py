# file_processor.py

import os
import fitz
import pytesseract
from PIL import Image
from docx import Document

# Set tesseract path (Windows)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def extract_text_from_pdf(path):

    text = ""
    doc = fitz.open(path)

    for page in doc:
        text += page.get_text()

    return text


def extract_text_from_docx(path):

    doc = Document(path)
    text = "\n".join([p.text for p in doc.paragraphs])

    return text


def extract_text_from_txt(path):

    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def extract_text_from_image(path):

    img = Image.open(path)

    text = pytesseract.image_to_string(img)

    return text


def extract_text(path):

    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        return extract_text_from_pdf(path)

    elif ext == ".docx":
        return extract_text_from_docx(path)

    elif ext == ".txt":
        return extract_text_from_txt(path)

    elif ext in [".png", ".jpg", ".jpeg"]:
        return extract_text_from_image(path)

    else:
        return ""