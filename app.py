# 설치 필요:
# pip install streamlit sentence-transformers faiss-cpu python-docx PyMuPDF scikit-learn keybert

import os
import fitz
import docx
import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from keybert import KeyBERT
import streamlit as st

# --- 1️⃣ 문서 읽기 함수 ---
def read_document_paragraphs(path):
    paragraphs = []
    if path.endswith(".pdf"):
        doc = fitz.open(path)
        for page in doc:
            text = page.get_text("text")
            for p in text.split("\n"):
                if p.strip():
                    paragraphs.append(p.strip())
    elif path.endswith(".docx"):
        if os.path.basename(path).startswith("~$"):
            return []
        d = docx.Document(path)
        for p in d.paragraphs:
            if p.text.strip():
                paragraphs.append(p.text.strip())
    return paragraphs

# --- 2️⃣ 모델 로드 ---
st.set_page_config(page_title="Document Search & Keyword System", layout="wide")
st.title("문서 검색 및 키워드 추출 시스템")
st.info("문서를 업로드하고 검색어를 입력하면 관련 문단과 키워드를 확인할 수 있습니다.")

model = SentenceTransformer('sentence-transformers/LaBSE')
embedding_dim = model.get_sentence_embedding_dimension()
kw_model = KeyBERT(model=model)
stopwords_ko = ["은", "는", "이", "가", "의", "에", "을", "를", "와", "과", "도", "로", "으로"]

# --- 3️⃣ FAISS DB 경로 ---
index_file = "vector_index.faiss"
data_file = "doc_data.pkl"

# --- 4️⃣ DB 로드 또는 새로 생성 ---
if os.path.exists(index_file) and os.path.exists(data_file):
    st.info("기존 벡터 DB 로드 중...")
    index = faiss.read_index(index_file)
    with open(data_file, "rb") as f:
        data = pickle.load(f)
        doc_names = data["names"]
        doc_paragraphs = data["paragraphs"]
        doc_embeddings = data["embeddings"]
        doc_keywords = data["keywords"]
else:
    st.info("새 벡터 DB 생성 중...")
    index = faiss.IndexFlatL2(embedding_dim)
    doc_names, doc_paragraphs, doc_embeddings, doc_keywords = [], [], [], []

# --- 5️⃣ 문서 업로드 및 벡터화 ---
with st.expander("문서 업로드 및 벡터화", expanded=True):
    uploaded_files = st.file_uploader("문서를 선택하세요 (.pdf 또는 .docx)", accept_multiple_files=True)
    if uploaded_files:
        if not os.path.exists("./documents"):
            os.makedirs("./documents")
        for file in uploaded_files:
            file_name = file.name
            if file_name.startswith("~$") or not (file_name.endswith(".pdf") or file_name.endswith(".docx")):
                continue

            temp_path = os.path.join("./documents", file_name)
            with open(temp_path, "wb") as f:
                f.write(file.getbuffer())

            paragraphs = read_document_paragraphs(temp_path)
            for i, p in enumerate(paragraphs):
                if (file_name, i) in [(d[0], d[1]) for d in doc_paragraphs]:
                    continue

                emb = model.encode([p])[0]
                index.add(np.array([emb], dtype='float32'))
                doc_names.append(file_name)
                doc_paragraphs.append((file_name, i))
                doc_embeddings.append(emb)

                keywords = kw_model.extract_keywords(p, keyphrase_ngram_range=(1,2), stop_words="english", top_n=10)
                keywords_list = [kw for kw, score in keywords if not any(sw in kw for sw in stopwords_ko)]
                doc_keywords.append(keywords_list)

        # DB 저장
        faiss.write_index(index, index_file)
        with open(data_file, "wb") as f:
            pickle.dump({
                "names": doc_names,
                "paragraphs": doc_paragraphs,
                "embeddings": doc_embeddings,
                "keywords": doc_keywords
            }, f)
        st.success("문서 벡터화 및 키워드 저장 완료!")

# --- 6️⃣ 검색 기능 ---
with st.expander("문서 검색", expanded=True):
    query = st.text_input("검색어 입력")
    top_k = st.slider("상위 몇 개 결과를 보여드릴까요?", 1, 10, 5)
    if st.button("검색") and query:
        if len(doc_embeddings) == 0:
            st.warning("분석할 문서가 없습니다.")
        else:
            query_emb = model.encode([query])[0].reshape(1, -1)
            k = min(top_k, len(doc_embeddings))
            distances, indices = index.search(np.array(query_emb, dtype='float32'), k)

            st.subheader(f"검색 결과 (상위 {k}개)")
            for rank, idx in enumerate(indices[0]):
                sim = cosine_similarity([query_emb[0]], [doc_embeddings[idx]])[0][0]
                doc_file, para_idx = doc_paragraphs[idx]
                st.markdown("---")
                st.markdown(f"**{rank+1}. {doc_file} - 문단 {para_idx}**")
                st.markdown(f"- 유사도: {sim:.4f}, 거리: {distances[0][rank]:.4f}")
                st.markdown(f"- 키워드: {', '.join(doc_keywords[idx])}")
