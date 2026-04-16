"""
Stáhne multilingvální model pro hybrid chunking v Doclingu.

Model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
- Podporuje 50+ jazyků včetně češtiny
- 384-dimenzionální embeddingy
- Kompatibilní s Docling HybridChunker

Použití v Doclingu:
    from docling_core.transforms.chunker import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

    tokenizer = HuggingFaceTokenizer.from_pretrained(
        model_name="./docling-models/paraphrase-multilingual-MiniLM-L12-v2",
        max_tokens=256,
    )
    chunker = HybridChunker(tokenizer=tokenizer)
"""

from pathlib import Path
from huggingface_hub import snapshot_download

MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TARGET_DIR = Path(__file__).parent / "docling-models" / "paraphrase-multilingual-MiniLM-L12-v2"


def main():
    print(f"Stahuji model: {MODEL_ID}")
    print(f"Cílová složka: {TARGET_DIR}")

    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=str(TARGET_DIR),
    )

    print(f"Model úspěšně stažen do: {TARGET_DIR}")


if __name__ == "__main__":
    main()
