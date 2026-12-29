import re
import numpy as np
import pymupdf
import spacy
from sentence_transformers import SentenceTransformer

def load_models():
    """Load spaCy English pipeline and the local Hugging Face sentence transformer."""
    nlp = spacy.load("en_core_web_sm")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return nlp, model


def extract_sentences_from_pdf(pdf_bytes: bytes, nlp) -> list[dict]:
    """
    Extracts text page-by-page, normalizes line breaks/whitespace,
    and uses spaCy dependency parsing to split into clean sentences.
    """
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    chunks = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        raw_text = page.get_text("text")
        if not raw_text.strip():
            continue

        # PDFs hard-wrap lines; normalize whitespace so spaCy parses full sentences cleanly
        clean_text = re.sub(r"\s+", " ", raw_text).strip()
        spacy_doc = nlp(clean_text)

        # For each sentence in doc...
        for sent in spacy_doc.sents:
            sent_text = sent.text.strip()
            # Filter out tiny fragments like page numbers, headers, or lone symbols
            if len(sent_text.split()) >= 4:
                chunks.append({
                    "text": sent_text,
                    "page": page_num,  # 0-indexed internally
                })

    doc.close()
    return chunks


def build_embeddings(chunks: list[dict], model: SentenceTransformer) -> np.ndarray:
    """Encodes all extracted sentences into L2-normalized 384-dimensional vectors."""
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(embeddings, dtype=np.float32)


def semantic_search(
    query: str,
    chunks: list[dict],
    embeddings: np.ndarray,
    model: SentenceTransformer,
    top_k: int = 5,
    min_score: float = 0.25,
) -> list[dict]:
    """
    Computes cosine similarity via dot product on L2-normalized vectors.
    (**Because vectors are unit length, dot product == cosine similarity.**)
    """
    query_vec = model.encode(query, normalize_embeddings=True)

    # compute the dot product between each embedding vector in embeddings and the single query vector
    scores = embeddings @ query_vec

    top_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in top_indices:
        score = float(scores[idx])
        if score >= min_score:
            results.append({
                "text": chunks[idx]["text"],
                "page": chunks[idx]["page"],
                "score": score,
            })
    return results


def highlight_pdf_and_render(pdf_bytes: bytes, results: list[dict]):
    """
    Locates matched sentences in the PDF, draws yellow highlight annotations,
    and renders only the highlighted pages to crisp PNG images for display.
    """
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    highlighted_pages = set()

    for res in results:
        page_num = res["page"]
        page = doc[page_num]
        sentence = res["text"]

        quads = page.search_for(sentence, quads=True)
        # Fallback if PDF hyphenation/spacing breaks exact full-sentence matching
        if not quads:
            words = sentence.split()
            if len(words) > 6:
                quads = page.search_for(" ".join(words[:6]), quads=True)

        if quads:
            annot = page.add_highlight_annot(quads)
            annot.set_colors(stroke=(1, 0.9, 0.2))  # yellow highlight
            annot.update()
            highlighted_pages.add(page_num)

    rendered_pages = {}

    # Iterate through page numbers in highlighted pages in ascending order...
    for p_num in sorted(highlighted_pages):
        pix = doc[p_num].get_pixmap(dpi=150) # dpi value good for UI preview

        # convert the rendered image into raw PNG bytes (instead of saving to disk) and store them in the dict (for Streamlit)
        rendered_pages[p_num] = pix.tobytes("png")

    annotated_pdf_bytes = doc.tobytes()
    doc.close()
    return annotated_pdf_bytes, rendered_pages