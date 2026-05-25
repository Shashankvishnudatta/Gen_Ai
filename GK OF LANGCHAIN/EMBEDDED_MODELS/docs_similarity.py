from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
# Example documents
documents = [   "The cat is on the roof.",                                                                      
    "The dog is in the garden.",                                                                             
    "The cat is sleeping on the couch.",                                                                    
    "The dog is barking loudly.",                                                                            
    "The cat and the dog are friends."                                                                      
]
query = "Find the location of the cat or dog."
query_embedding = embeddings.embed_query(query)
# Generate embeddings for the documents
document_embeddings = embeddings.embed_documents(documents)
# Compute cosine similarity between the query and the documents
similarity_scores = cosine_similarity([query_embedding], document_embeddings)[0]

index , scores =sorted(list(enumerate(similarity_scores)), key=lambda x: x[1])[-1]

print(f"Query: {query}")
print(f"Document: '{documents[index]}' - Similarity Score: {scores:.4f}")      

