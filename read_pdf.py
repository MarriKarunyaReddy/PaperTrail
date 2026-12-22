from pypdf import PdfReader

reader = PdfReader("attention.pdf")
print(reader.pages[0].extract_text())