from pypdf import PdfReader

reader = PdfReader("the-time-machine.pdf")

num_pages = len(reader.pages)
corpus = []

# {format dict : "id": f"tm_page_{i}", "title": f"The Time Machine - p.{i+1}", "text": cleaned}
for i, page in enumerate(reader.pages):
    raw = page.extract_text()

    if not raw:
        continue

    cleaned = " ".join(raw.split())

    corpus.append({"id": f"tm_page_{i}", "title": f"The Time Machine - p.{i+1}", "text": cleaned})















