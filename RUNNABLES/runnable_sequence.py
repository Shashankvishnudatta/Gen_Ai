from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence
from dotenv import load_dotenv
load_dotenv()

prompt1=PromptTemplate(
    template="write joke about {topic}",
    input_variables=["topic"]
)
prompt2=PromptTemplate(
    template="give the explanation of this joke {joke}",
    input_variables=["joke"]
)
llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-4-Scout-17B-16E-Instruct",
    task="text-generation"
)
model=ChatHuggingFace(llm=llm)
parser=StrOutputParser()

chain=RunnableSequence(prompt1,model,parser,prompt2,model,parser)
print(chain.invoke({"topic":"love"}))
