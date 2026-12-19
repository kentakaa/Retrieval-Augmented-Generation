from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()
persist_directory = "db/chroma_db"

model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(
    persist_directory=persist_directory,
    embedding_function=model,
    collection_metadata={"hnsw:space": "cosine"},
)
# searching for relevant docs via query.
query = "When was SpaceX founded" 

retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 5})
rel_docs = retriever.invoke(query)
print(f"Retrieved {len(rel_docs)} documents")
# displaying result
for i, doc in enumerate(rel_docs, 1):
    print(f"Document {i}:\n{doc.page_content}\n")

results_with_scores = db.similarity_search_with_score(query, k=5)
for i, (doc, score) in enumerate(results_with_scores, 1):
    similarity = 1 - (score / 2)
    print(f"Document {i} (similarity: {similarity}):\n{doc.page_content[:100]}\n")

combined_input = f"""Answer this question using ONLY the information explicitly stated in the documents below: {query}

Documents:
{chr(10).join([f"- {doc.page_content}" for doc in rel_docs])}

The exact wording in the question may not match the documents exactly (e.g., "processor" vs "chip"). Treat closely related terms as equivalent if the documents clearly describe the same subject matter. Do not use any knowledge beyond what's in these documents. If truly no relevant information exists, respond: "I don't have enough information to answer that question based on the provided documents."
"""

# model api variable or key
llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash")

# define the messages for the model
messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content=combined_input),
]

# Invoke the model with the combined input
result = llm.invoke(messages)

# display the full result and content only
print("\n--- Generated Response ---")
if isinstance(result.content, list):
    answer_text = next(
        (block["text"] for block in result.content if block.get("type") == "text"), ""
    )
else:
    answer_text = result.content
print("Content only:")
print(answer_text)
