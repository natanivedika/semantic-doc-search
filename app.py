import streamlit as st
from engine import (
    load_models,
    extract_sentences_from_pdf,
    build_embeddings,
    semantic_search,
    highlight_pdf_and_render,
)

st.set_page_config(
    page_title="Local Semantic PDF Search",
    layout="wide",
)


@st.cache_resource
def get_models():
    return load_models()


st.title("Local Document Search & Visualization Engine")
st.caption(
    "Semantic search powered by spaCy, Sentence-Transformers (`all-MiniLM-L6-v2`), and PyMuPDF."
)

with st.sidebar:
    st.header("Search Settings")
    top_k = st.slider("Max matches (Top-K)", min_value=1, max_value=10, value=3)
    min_score = st.slider(
        "Min similarity score", min_value=0.0, max_value=1.0, value=0.25, step=0.05
    )

uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])

if uploaded_file is not None:
    pdf_bytes = uploaded_file.read()
    nlp, model = get_models()

    # Cache sentence extraction & embeddings per file so re-querying is instant
    file_id = f"{uploaded_file.name}_{len(pdf_bytes)}"
    if st.session_state.get("file_id") != file_id:
        with st.spinner("Extracting sentences with spaCy and computing embeddings..."):
            chunks = extract_sentences_from_pdf(pdf_bytes, nlp)
            embeddings = build_embeddings(chunks, model)
            st.session_state["file_id"] = file_id
            st.session_state["chunks"] = chunks
            st.session_state["embeddings"] = embeddings

    chunks = st.session_state["chunks"]
    embeddings = st.session_state["embeddings"]

    st.success(f"Indexed **{len(chunks)}** sentences from `{uploaded_file.name}`.")

    query = st.text_input(
        "Enter a conceptual search query:",
        placeholder="e.g., financial losses, revenue decline, avoiding cloud APIs...",
    )

    if query:
        results = semantic_search(
            query, chunks, embeddings, model, top_k=top_k, min_score=min_score
        )

        if not results:
            st.warning(
                "No matches met the minimum similarity threshold. Try lowering it in the sidebar."
            )
        else:
            annotated_pdf, rendered_pages = highlight_pdf_and_render(pdf_bytes, results)

            col1, col2 = st.columns([1, 1.3], gap="large")

            with col1:
                st.subheader("Top Matches")
                for i, r in enumerate(results, start=1):
                    with st.container(border=True):
                        st.markdown(
                            f"**#{i} — Page {r['page'] + 1}** | Similarity: `{r['score']:.3f}`"
                        )
                        st.write(r["text"])

                st.download_button(
                    label="Download Highlighted PDF",
                    data=annotated_pdf,
                    file_name=f"highlighted_{uploaded_file.name}",
                    mime="application/pdf",
                )

            with col2:
                st.subheader("Visualized PDF Pages")
                for p_num, img_bytes in rendered_pages.items():
                    st.image(
                        img_bytes,
                        caption=f"Page {p_num + 1}",
                        use_container_width=True,
                    )
else:
    st.info("Upload a PDF above to get started.")