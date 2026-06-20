"""
indexer.py - simple numpy-based vector store (no faiss needed)
"""
import json, os, pickle, re
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

BOOKS_FILE = "data/books.json"
INDEX_DIR  = "faiss_index"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


def is_clean_summary(summary: str) -> bool:
    """تشخیص اینکه خلاصه واقعی و سالم است (نه باقی‌مانده HTML/CSS و نه خیلی کوتاه)"""
    if not summary or len(summary.strip()) < 50:
        return False
    junk_markers = ["<div", "<p", "<span", "style=", "font-size", "color:#", "{", "}"]
    lowered = summary.lower()
    if any(marker in lowered for marker in junk_markers):
        return False
    return True


def build_text(book):
    parts = []
    if book.get("title"):   parts.append(f"عنوان: {book['title']}")
    if book.get("author"):  parts.append(f"نویسنده: {book['author']}")
    if book.get("genre"):   parts.append(f"ژانر: {book['genre']}")
    if book.get("summary"): parts.append(f"خلاصه: {book['summary']}")
    return "\n".join(parts)

def main():
    os.makedirs(INDEX_DIR, exist_ok=True)

    # Load books
    if not os.path.exists(BOOKS_FILE):
        print(f"ERROR: {BOOKS_FILE} not found. Run crawler.py first.")
        return

    with open(BOOKS_FILE, encoding="utf-8") as f:
        books = json.load(f)
    print(f"Loaded {len(books)} books.")

    # Build model
    print("Loading embedding model (first time downloads ~500MB)...")
    model = SentenceTransformer(MODEL_NAME)
    print("Model loaded.")

    # Build documents and metadata
    documents, metadatas = [], []
    skipped = 0
    for book in tqdm(books, desc="Processing books"):
        title = book.get("title", "").strip()
        summary = book.get("summary", "").strip()

        # حذف کتاب‌هایی که عنوان ندارند یا خلاصه‌شان آلوده/خراب است
        if not title:
            skipped += 1
            continue
        if not is_clean_summary(summary):
            skipped += 1
            continue

        text = build_text(book)
        if not text.strip():
            skipped += 1
            continue

        documents.append(text)
        metadatas.append({
            "title":   title,
            "author":  book.get("author", ""),
            "genre":   book.get("genre", ""),
            "source":  book.get("source", ""),
            "url":     book.get("url", ""),
            "link_note": book.get("link_note", ""),
            "summary": summary[:500],
        })

    if skipped:
        print(f"Skipped {skipped} low-quality entries (missing/corrupted summary).")

    # Create embeddings
    print("Creating embeddings...")
    embeddings = model.encode(documents, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    # Save everything
    np.save(os.path.join(INDEX_DIR, "embeddings.npy"), embeddings)
    with open(os.path.join(INDEX_DIR, "documents.pkl"), "wb") as f:
        pickle.dump(documents, f)
    with open(os.path.join(INDEX_DIR, "metadatas.pkl"), "wb") as f:
        pickle.dump(metadatas, f)

    # Create a marker file
    with open(os.path.join(INDEX_DIR, "books.index"), "w") as f:
        f.write(f"numpy_index\n{len(documents)}")

    print(f"\nSUCCESS: {len(documents)} books indexed in '{INDEX_DIR}/'")
    print("Files created:")
    for fn in os.listdir(INDEX_DIR):
        print(f"  - {fn}")

    # Quick test
    print("\nTest search: 'رمان فارسی'")
    q = model.encode(["رمان فارسی"], normalize_embeddings=True).astype("float32")
    scores = (embeddings @ q.T).flatten()
    top3 = np.argsort(scores)[::-1][:3]
    for i, idx in enumerate(top3):
        print(f"  [{i+1}] {metadatas[idx]['title']} (score={scores[idx]:.4f})")

if __name__ == "__main__":
    main()
