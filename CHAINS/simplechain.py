from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

llm= HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-4-Scout-17B-16E-Instruct",
    task="text-generation"
)
model = ChatHuggingFace(llm=llm)

template= PromptTemplate(
    template="give me 5 facts of topic {topic}",
    input_variables=["topic"]
)

parser= StrOutputParser()

chain = template|model|parser
res=chain.invoke({"topic":"lord shashank vishnu datta"})
print(res)

chain.get_graph().print_ascii()