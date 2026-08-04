from pypdf import PdfReader

reader = PdfReader("the-time-machine.pdf")

num_pages = len(reader.pages)
time_machine_corpus = []

# {format dict : "id": f"tm_page_{i}", "title": f"The Time Machine - p.{i+1}", "text": cleaned}
for i, page in enumerate(reader.pages):
    raw = page.extract_text()

    if not raw:
        continue

    cleaned = " ".join(raw.split())

    time_machine_corpus.append({"id": f"time_machine_page_{i}", "title": f"The Time Machine - p.{i+1}","dataset": "literature", "text": cleaned})















