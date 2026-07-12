from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader(r"E:\GIT PROJECTS\LANGCHAIN_MODELS\RAG\DOCUMENT LOADERS\ASVD.pdf")
docs = loader.load()

print(docs[0].page_content)   # prints text from the first page
