from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tempfile
import shutil
from dotenv import load_dotenv

load_dotenv()

embeddings_model=OpenAIEmbeddings(model="text-embedding-3-small")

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



def chroma_basic():
    with tempfile.TemporaryDirectory() as tmpdir:
        vectorstore=Chroma.from_documents(
            documents=SAMPLE_DOCS, embedding=embeddings_model, persist_directory=tmpdir
        )
        print(
            f"Vector store created {vectorstore._collection.count()} documents and persisted."
        )

        query="what is LangChain?"
        results=vectorstore.similarity_search(query, k=2)

        print(f"Top 2 results for query '{query}':")
        for i,doc in enumerate(results):
            print(
                f"Result {i+1}: {doc.page_content} (Source: {doc.metadata})"
            )

def similarity_search_with_score():
    with tempfile.TemporaryDirectory() as tmpdir:
        vectorstore=Chroma.from_documents(
            documents=SAMPLE_DOCS, embedding=embeddings_model, persist_directory="./chroma_db"
        )

        query="Explain Vector Store"
        results_with_scores=vectorstore.similarity_search_with_score(query,k=3)
        print(f"Top 3 results with scores for query '{query}'")
        for i, (doc,score) in enumerate(results_with_scores):
            final_score=1/(1+score)
            print(
                f"Result {i+1}: {doc.page_content} (Score: {final_score:.4f}, Source: {doc.metadata['source']})"
            )
def metadata_filtering():
    with tempfile.TemporaryDirectory() as tmpdir:
        vectorstore=Chroma.from_documents(
            documents=SAMPLE_DOCS,embedding=embeddings_model,persist_directory="./chroma_db"
        )
        query="What databases are available?"

        results=vectorstore.similarity_search(query=query, k=5)
        print(f"Results without metadata filtering for query '{query}':")
        for i, doc in enumerate(results):
            print(
                f"Result {i+1}: {doc.page_content} (Source: {doc.metadata})"
            )
        
        filter_criteria={"topic":"database"}
        filtered_results=vectorstore.similarity_search(
            query, k=5, filter=filter_criteria
        )
        print(f"\nResults with metadata filtering for query '{query}':")
        for i, doc in enumerate(filtered_results):
            print(
                f"Result {i+1}: {doc.page_content} (Source: {doc.metadata['source']})"
            )



if __name__=="__main__":
    # chroma_basic()
    # similarity_search_with_score()
    metadata_filtering()
        