from langchain_huggingface import HuggingFaceEmbeddings


embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
result = embeddings.embed_query("shashank vishnu datta loves A")
print(str(result))
## we can also give many text and also convert them into vectors in that instead of embed_query we can use embed_documents