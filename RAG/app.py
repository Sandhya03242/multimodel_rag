import chromadb

client = chromadb.Client()

collection = client.get_or_create_collection("test_collection")

documents = [
    {"id": "doc1", "text": "Hello, World"},
    {"id": "doc2", "text": "How are you"},
    {"id": "doc3", "text": "Goodbye, see you later!"}
]

collection.upsert(
    ids=[doc["id"] for doc in documents],
    documents=[doc["text"] for doc in documents]
)

result = collection.query(
    query_texts=["Hello World"],
    n_results=3
)

print(result)


