import os
import fitz  # PyMuPDF for PDF
import docx
import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from keybert import KeyBERT

# --- 1️⃣ 문서 읽기 함수 (문단 단위) ---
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
        # Word 임시 파일(~$) 제외
        if os.path.basename(path).startswith("~$"):
            return []
        d = docx.Document(path)
        for p in d.paragraphs:
            if p.text.strip():
                paragraphs.append(p.text.strip())
    else:
        raise ValueError("지원하지 않는 파일 형식입니다.")
    return paragraphs

# --- 2️⃣ 다국어 임베딩 모델 & 키워드 모델 로드 ---
model = SentenceTransformer('sentence-transformers/LaBSE')
embedding_dim = model.get_sentence_embedding_dimension()
kw_model = KeyBERT(model=model)

# 한글 stopwords
stopwords_ko = ["은", "는", "이", "가", "의", "에", "을", "를", "와", "과", "도", "로", "으로"]

# --- 3️⃣ FAISS 인덱스 및 데이터 파일 경로 ---
index_file = "vector_index.faiss"
data_file = "doc_data.pkl"

# --- 4️⃣ FAISS 인덱스와 문서 데이터 로드 또는 새로 생성 ---
if os.path.exists(index_file) and os.path.exists(data_file):
    print("💾 저장된 벡터 DB 로드 중...")
    index = faiss.read_index(index_file)
    with open(data_file, "rb") as f:
        data = pickle.load(f)
        doc_names = data["names"]
        doc_paragraphs = data["paragraphs"]
        doc_embeddings = data["embeddings"]
        doc_keywords = data["keywords"]
else:
    print("🆕 새 벡터 DB 생성 중...")
    index = faiss.IndexFlatL2(embedding_dim)
    doc_names = []
    doc_paragraphs = []
    doc_embeddings = []
    doc_keywords = []

# --- 5️⃣ 폴더 내 문서 읽고 벡터화 및 키워드 추출 ---
folder_path = "./documents"
if not os.path.exists(folder_path):
    os.makedirs(folder_path)
    print(f"📁 '{folder_path}' 폴더를 생성했습니다. 문서를 넣고 다시 실행하세요.")

for file_name in os.listdir(folder_path):
    # Word 임시 파일 제외
    if file_name.startswith("~$") or not (file_name.endswith(".pdf") or file_name.endswith(".docx")):
        continue

    file_path = os.path.join(folder_path, file_name)
    paragraphs = read_document_paragraphs(file_path)
    if not paragraphs:
        continue

    for i, p in enumerate(paragraphs):
        if (file_name, i) in [(d[0], d[1]) for d in doc_paragraphs]:
            continue

        emb = model.encode([p])[0]
        index.add(np.array([emb], dtype='float32'))
        doc_names.append(file_name)
        doc_paragraphs.append((file_name, i))
        doc_embeddings.append(emb)

        # 키워드 추출 (한글 stopwords 직접 제거)
        keywords = kw_model.extract_keywords(
            p,
            keyphrase_ngram_range=(1,2),
            stop_words="english",
            top_n=10
        )
        # 한글 stopwords 제거
        keywords_list = [kw for kw, score in keywords if not any(sw in kw for sw in stopwords_ko)]
        doc_keywords.append(keywords_list)

        print(f"✅ {file_name} 문단 {i} 임베딩 및 키워드 저장 완료: {keywords_list}")

# --- 6️⃣ 벡터 DB 저장 ---
faiss.write_index(index, index_file)
with open(data_file, "wb") as f:
    pickle.dump({
        "names": doc_names,
        "paragraphs": doc_paragraphs,
        "embeddings": doc_embeddings,
        "keywords": doc_keywords
    }, f)
print("💾 벡터 DB, 문단 데이터, 키워드 저장 완료!")

# --- 7️⃣ 검색 함수 ---
def search_documents(query, top_k=5):
    if len(doc_embeddings) == 0:
        print("\n❌ 분석할 문서가 없습니다.")
        return

    query_emb = model.encode([query])[0].reshape(1, -1)
    k = min(top_k, len(doc_embeddings))
    distances, indices = index.search(np.array(query_emb, dtype='float32'), k)

    print(f"\n🔍 검색 결과 (상위 {k}개):")
    for rank, idx in enumerate(indices[0]):
        sim = cosine_similarity([query_emb[0]], [doc_embeddings[idx]])[0][0]
        doc_file, para_idx = doc_paragraphs[idx]
        print(f"{rank+1}. {doc_file} - 문단 {para_idx} (distance={distances[0][rank]:.4f}, cosine={sim:.4f})")
        print(f"   🔑 키워드: {doc_keywords[idx]}")

# --- 8️⃣ 사용자 입력 검색 ---
while True:
    query = input("\n🔎 검색할 문장을 입력하세요 (종료: exit): ").strip()
    if query.lower() in ["exit", "quit"]:
        print("프로그램 종료")
        break
    elif not query:
        print("❌ 검색어를 입력하세요.")
        continue
    search_documents(query)
