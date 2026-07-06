import os
import re
import tempfile
from pathlib import Path
from langchain_unstructured import UnstructuredLoader
from langchain_core.documents import Document
from unstructured.cleaners.core import clean_extra_whitespace
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()


# ----------------------DOCUMENT-------------------------------------------------------

def fix_hyphen_linebreak(text: str) -> str:
    text = re.sub(r'(\w+)-\s(\w+)', r'\1\2', text)
    return text

loader = UnstructuredLoader(
    "C:\multimodel_rag\RAG\hybrid_rag\harry-potter-and-the-half-blood-prince-j.k.-rowling.pdf",
    mode="elements",
    post_processors=[
        fix_hyphen_linebreak,
        clean_extra_whitespace
    ]
)

docs = loader.load()


clean_docs = [doc for doc in docs
              if doc.metadata.get("category") not in ['Footer', 'Header']]
full_text="\n".join(doc.page_content for doc in clean_docs)
fixed_text = fix_hyphen_linebreak(full_text)
lines = fixed_text.split("\n")
story_lines = lines[2:-8]
story_text = "\n".join(story_lines).strip()
chapters = re.split(r'\n(?=CHAPTER\s+[A-Z]+)', story_text)



docs_cleaned=[]
for i in chapters:
    lines=i.strip().split("\n")
    chapter_number=lines[0]
    chapter_title=lines[1] if len(lines)>1 else ""
    content=" ".join(lines[2:])

    doc=Document(
        page_content=content,
        metadata={
            "chapter_number":chapter_number,
            "chapter_title":chapter_title
        }
    )
    docs_cleaned.append(doc)

# ----SPLITTING------------------------------------------

recursive_splitter=RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50,
    separators=["\n\n","\n","."," "]
)
chunks=recursive_splitter.split_documents(docs_cleaned)


#----------------------------  EMBEDDING MODEL-----------------------------------------

embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

vector_store = Chroma(
    collection_name="chunk",
    embedding_function=embeddings,
    chroma_cloud_api_key=os.getenv("CHROMA_API_KEY"),
    tenant=os.getenv("CHROMA_TENANT"),
    database=os.getenv("CHROMA_DATABASE")
)
batch_size = 100

for i in range(0, len(chunks), batch_size):
    batch = chunks[i:i + batch_size]
    vector_store.add_documents(batch)
    print(f"Vector batch {i//batch_size + 1} uploaded")


vector_retriever=vector_store.as_retriever(search_kwargs={"k":15})
# print("vector retriever ready")



bm25_retriever=BM25Retriever.from_documents(chunks,k=15)
# print("BM25 retriever ready")

ensemble_retriever=EnsembleRetriever(
    retrievers=[vector_retriever,bm25_retriever],
    weights=[0.3,0.7]
)
# print("Hybrid retrieve Ready")

def test_query(query,name,retriever):
    """Test a query and show results"""
    results=retriever.invoke(query)
    print(f"\\n{name} - Query: \'{query}\'")
    for i ,doc in enumerate(results):
        print(f"\nResult {i}")
        print(doc.page_content)
        print("-"*50)
    return results

test_queries=["You dare use my own spells against me, Potter",
              "who is Half-Blood Prince"]


for query in test_queries:
    print("="*60)
    vector_results=test_query(query,"VECTOR",vector_retriever)
    bm25_results=test_query(query,"BM25",bm25_retriever)
    hybrid_results=test_query(query,"HYBRID",ensemble_retriever)




