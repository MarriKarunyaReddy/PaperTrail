from pypdf import PdfReader

reader = PdfReader("attention.pdf")
text = ""
for page in reader.pages:
    text += page.extract_text() + "\n"

chunk_size = 800
overlap = 100
chunks = []
start = 0
while start < len(text):
    chunks.append(text[start:start + chunk_size])
    start += chunk_size - overlap

print(len(chunks))
print(chunks[5])