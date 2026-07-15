from langchain_community.document_loaders import TextLoader
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# ✅ Correct path (raw string avoids escape issues)
loader = TextLoader(r"E:\GIT PROJECTS\LANGCHAIN_MODELS\RAG\DOCUMENT LOADERS\love.txt")

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-4-Scout-17B-16E-Instruct",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)
parser = StrOutputParser()
docs = loader.load()

prompt = PromptTemplate(
    template="give me bullet points for this topic: {topic}",
    input_variables=["topic"]
)

chain = prompt | model | parser
print(chain.invoke({"topic": docs[0].page_content}))
