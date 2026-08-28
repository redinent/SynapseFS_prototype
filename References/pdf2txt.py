import sys
try:
    import pypdf
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pypdf"])
    import pypdf

def pdf_to_text(pdf_path, txt_path):
    with open(pdf_path, "rb") as f:
        reader = pypdf.PdfReader(f)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text)

if __name__ == "__main__":
    pdf_to_text("ByteGrouping.pdf", "ByteGrouping.txt")
    pdf_to_text("FM-Delta.pdf", "FM-Delta.txt")
    print("Done")
