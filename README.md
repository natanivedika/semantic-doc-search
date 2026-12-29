# Local Document Search & Visualization Engine

A local semantic PDF search engine built from scratch—no external LLM APIs or black-box RAG wrappers required. Upload any PDF, search by **meaning** instead of exact keywords, and view yellow highlights directly onto the matching PDF pages (with an option to download the annotated PDF).

Traditional `Ctrl + F` only performs exact character matching. Searching for *"getting fired unfairly"* will return **0 results** in a document that writes *"wrongful termination of employment"*

This project implements the core retrieval mechanics of modern RAG (Retrieval-Augmented Generation) pipelines under the hood—tokenization, dense embeddings, vector math, and spatial PDF coordinate mapping—completely locally on CPU.

## About the project:
1. **PDF Ingestion & Sentence Segmentation (`PyMuPDF` + `spaCy`)**
   - Extracts text page-by-page using `pymupdf` (avoiding the deprecated `fitz` alias).
   - Normalizes PDF line breaks and whitespace before passing text to `spaCy` (`en_core_web_sm`), using dependency parsing so abbreviations (`Dr.`, `Jan. 2nd`) don't break sentences.
2. **Dense Vector Embeddings (`Sentence-Transformers`)**
   - Encodes each sentence locally into a 384-dimensional, L2-normalized dense vector using `all-MiniLM-L6-v2`.
3. **Asymmetrical Vector Search (`NumPy`)**
   - Because both document and query embeddings are unit-normalized (`normalize_embeddings=True`), **Cosine Similarity reduces to a single matrix dot product** (`embeddings @ query_vec`), eliminating the need for `scikit-learn`.
4. **Spatial Coordinate Mapping & UI (`PyMuPDF` + `Streamlit`)**
   - Maps ranked sentences back to physical PDF bounding boxes (`quads`) with fallback chunking for hyphenated/wrapped lines.
   - Draws inline yellow highlight annotations, renders matched pages at 150 DPI in Streamlit, and exports the downloadable annotated PDF.

## Getting Started
```bash
# 1. Clone the repository
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1

# 3. Install dependencies & spaCy model
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 4. Run the Streamlit app
python -m streamlit run app.py