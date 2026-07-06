import os
import re
import tempfile
from pathlib import Path
from langchain_unstructured import UnstructuredLoader
from langchain_core.documents import Document
from unstructured.cleaners.core import clean_extra_whitespace
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()


def fix_hyphen_linebreak(text: str) -> str:
    text = re.sub(r'(\w+)-\s(\w+)', r'\1\2', text)
    return text

loader = UnstructuredLoader(
    "C:\multimodel_rag\RAG\chunking\harry-potter-and-the-half-blood-prince-j.k.-rowling.pdf",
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


recursive_splitter=RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50,
    separators=["\n\n","\n","."," "]
)
recursive_chunks=recursive_splitter.split_documents(docs_cleaned)
# print(f"Recursive chunk: {len(recursive_chunks)}")

# for i, chunk in enumerate(recursive_chunks):
#     content = chunk.page_content
#     print(f"\\n--- chunk {i+1} ({len(content)} chars) ---")
#     print(content[:100]+"..." if len(content)>100 else content[:10])

embeddings=OpenAIEmbeddings(model="text-embedding-3-large")

semantic_chunker=SemanticChunker(
    embeddings,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=90
)
semantic_chunks=semantic_chunker.split_documents(docs_cleaned)
# print(f"Semantic Chunk: {len(semantic_chunks)}")
# for i, chunk in enumerate(semantic_chunks):
#     content = chunk.page_content
#     print(f"\\n--- chunk {i+1} ({len(content)} chars) ---")
#     print(content[:100]+"..." if len(content)>100 else content[:10])


recursive_vectorstore = Chroma(
    collection_name="recursive_chunk",
    embedding_function=embeddings,
    chroma_cloud_api_key=os.getenv("CHROMA_API_KEY"),
    tenant=os.getenv("CHROMA_TENANT"),
    database=os.getenv("CHROMA_DATABASE")
)

# batch_size = 100

# for i in range(0, len(recursive_chunks), batch_size):
#     batch = recursive_chunks[i:i + batch_size]
#     recursive_vectorstore.add_documents(batch)
#     print(f"Recursive batch {i//batch_size + 1} uploaded")

semantic_vectorstore = Chroma(
    collection_name="semantic_chunk",
    embedding_function=embeddings,
    chroma_cloud_api_key=os.getenv("CHROMA_API_KEY"),
    tenant=os.getenv("CHROMA_TENANT"),
    database=os.getenv("CHROMA_DATABASE")
)

# batch_size = 100

# for i in range(0, len(semantic_chunks), batch_size):
#     batch = semantic_chunks[i:i + batch_size]
#     semantic_vectorstore.add_documents(batch)
#     print(f"Semantic batch {i//batch_size + 1} uploaded")

test_queries = [
    "Who is  Half-Blood Prince"
]


def test_retrieval(query,vectorstore,name):
    retriever=vectorstore.as_retriever(search_type="mmr",search_kwargs={"k":0})
    results=retriever.invoke(query)
    print(f'\\n{name} - Query: "{query}"')
    print(f"Retrieved: {results}")
    return results[0].page_content

print(f"\n{'='*60}")
print("  RETRIEVAL TESTS")
print(f"{'='*60}")

for query in test_queries:
    print("="*60)
    recursive_result=test_retrieval(query,recursive_vectorstore,"RECURSIVE")
    # print("="*60)
    # semantic_result=test_retrieval(query,semantic_vectorstore,"SEMANTIC")
