
import json
import re
from pathlib import Path
from docx import Document


BASE_DIR = Path(__file__).resolve().parents[1]

DOCX_PATH = BASE_DIR / "parkvilla.docx"
OUTPUT_PATH = BASE_DIR / "knowledge_base" / "faqs.json"


def extract_faqs():
    document = Document(str(DOCX_PATH))

    faqs = []
    current_faq = None

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()

        if not text or text == "---":
            continue

        question_match = re.match(r"^\d+\.\s+(.+)", text)

        if question_match:
            if current_faq:
                faqs.append(current_faq)

            current_faq = {
                "question": question_match.group(1),
                "answer": ""
            }

        elif current_faq:
            if current_faq["answer"]:
                current_faq["answer"] += "\n"

            current_faq["answer"] += text

    if current_faq:
        faqs.append(current_faq)

    return faqs


def save_faqs():
    faqs = extract_faqs()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(faqs, file, ensure_ascii=False, indent=4)

    print(f"Successfully extracted {len(faqs)} FAQs")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    save_faqs()
