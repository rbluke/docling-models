"""
Testovací skript pro zpracování PDF a DOCX souborů přes Docling.
Čte soubory ze složky 'input', provede OCR + hybrid chunking,
výsledky uloží do složky 'output'.

Vše běží offline - žádné stahování modelů.
"""

import os
import json

# Blokovat veškeré stahování z HuggingFace
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from pathlib import Path

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions, EasyOcrOptions
from docling.datamodel.base_models import InputFormat
import tiktoken
from docling_core.transforms.chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "docling-models"
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"


def build_converter() -> DocumentConverter:
    pipeline_options = PdfPipelineOptions(
        artifacts_path=str(MODELS_DIR),
        do_ocr=True,
        do_table_structure=True,
        ocr_options=EasyOcrOptions(
            lang=["cs", "en"],
            model_storage_directory=str(MODELS_DIR / "EasyOcr"),
            download_enabled=False,
        ),
    )

    return DocumentConverter(
        allowed_formats=[InputFormat.PDF, InputFormat.DOCX],
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        },
    )


def build_chunker() -> HybridChunker:
    tokenizer = OpenAITokenizer(
        tokenizer=tiktoken.encoding_for_model("text-embedding-3-small"),
        max_tokens=512,
    )
    return HybridChunker(tokenizer=tokenizer)


def process_file(file_path: Path, converter: DocumentConverter, chunker: HybridChunker):
    print(f"\n{'='*60}")
    print(f"Zpracovávám: {file_path.name}")
    print(f"{'='*60}")

    result = converter.convert(str(file_path))
    doc = result.document

    # Exportovat markdown
    markdown_text = doc.export_to_markdown()
    md_output = OUTPUT_DIR / f"{file_path.stem}.md"
    md_output.write_text(markdown_text, encoding="utf-8")
    print(f"  Markdown uložen: {md_output.name}")

    # Chunking
    chunks = list(chunker.chunk(doc))
    chunks_data = []
    for i, chunk in enumerate(chunks):
        chunks_data.append({
            "chunk_id": i,
            "text": chunk.text,
        })

    json_output = OUTPUT_DIR / f"{file_path.stem}_chunks.json"
    json_output.write_text(
        json.dumps(chunks_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"  Chunky uloženy: {json_output.name} ({len(chunks)} chunků)")


def main():
    INPUT_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    files = (
        list(INPUT_DIR.glob("*.pdf"))
        + list(INPUT_DIR.glob("*.docx"))
        + list(INPUT_DIR.glob("*.doc"))
    )

    if not files:
        print(f"Žádné soubory nenalezeny ve složce: {INPUT_DIR}")
        print("Vlož PDF nebo DOCX soubory do složky 'input' a spusť znovu.")
        return

    print(f"Nalezeno {len(files)} souborů ke zpracování.")
    print("Inicializuji modely (offline)...")

    converter = build_converter()
    chunker = build_chunker()

    for file_path in sorted(files):
        try:
            process_file(file_path, converter, chunker)
        except Exception as e:
            print(f"  CHYBA při zpracování {file_path.name}: {e}")

    print(f"\nHotovo! Výsledky jsou ve složce: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
