from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

embedding_model=OpenAIEmbeddings(model="text-embedding-3-small")


SAMPLE_DOCS = [
    Document(
        page_content="LangChain is a framework for developing applications powered by language models.",
        metadata={"source": "langchain_docs", "topic": "overview"},
    ),
    Document(
        page_content="LangGraph is a library for building stateful, multi-actor applications with LLMs.",
        metadata={"source": "langgraph_docs", "topic": "overview"},
    ),
    Document(
        page_content="Vector stores are databases optimized for storing and searching embeddings.",
        metadata={"source": "vector_guide", "topic": "database"},
    ),
    Document(
        page_content="RAG combines retrieval with generation for more accurate LLM responses.",
        metadata={"source": "rag_guide", "topic": "architecture"},
    ),
    Document(
        page_content="Embeddings convert text into numerical vectors for semantic similarity.",
        metadata={"source": "embeddings_guide", "topic": "fundamentals"},
    ),
    Document(
        page_content="Chroma is an open-source embedding database for AI applications.",
        metadata={"source": "chroma_docs", "topic": "database"},
    ),
    Document(
        page_content="FAISS is a library for efficient similarity search developed by Facebook.",
        metadata={"source": "faiss_docs", "topic": "database"},
    ),
    Document(
        page_content="Pinecone is a managed vector database service for production workloads.",
        metadata={"source": "pinecone_docs", "topic": "database"},
    ),
]


print(f"Loading {len(SAMPLE_DOCS)} documents")


vectorstore=Chroma.from_documents(
    SAMPLE_DOCS,
    embedding_model,
    collection_name="hybrid_search"
)


vector_retriever=vectorstore.as_retriever(search_kwargs={"k":3})
print("vector reetriever ready")


bm25_retriever=BM25Retriever.from_documents(
    SAMPLE_DOCS,
    k=3
)

print("BM25 retriever Ready")


ensemble_retriever=EnsembleRetriever(
    retrievers=[bm25_retriever,vector_retriever],
    weights=[0.5,0.5]
)

print("Hybrid retrieve Ready")





def test_query(query,name,retriever):
    """Test a query and show results"""
    results=retriever.invoke(query)
    print(f"\\n{name} - Query: \'{query}\'")
    for i ,doc in enumerate(results[:3]):
        preview=doc.page_content[:80]+"...."
        print(f"{i+1}.{preview}")
    return results


test_queries=[
    "Langchain",
    "LangGraph",
    "About Vector store",
    "RAG",
    "Explain langchain"
]


for query in test_queries:
    print("="*60)
    vector_results=test_query(query,"VECTOR",vector_retriever)
    bm25_results=test_query(query,"BM25",bm25_retriever)
    hybrid_results=test_query(query,"HYBRID",ensemble_retriever)


    

