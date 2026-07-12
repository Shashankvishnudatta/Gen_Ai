from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda, RunnableBranch

prompt1=PromptTemplate(
    template="write a detailed report of this {topic}",
    input_variables=["topic"]
)
prompt2=PromptTemplate(
    template="write a summary of this {topic}",
    input_variables=["topic"]
)
llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-4-Scout-17B-16E-Instruct",
    task="text-generation"
)
model=ChatHuggingFace(llm=llm)
parser=StrOutputParser()
repo_gen=RunnableSequence(prompt1,model,parser)
Branch=RunnableBranch(
    (lambda x:len(x.split())>500,RunnableSequence(prompt2,model,parser)),
    RunnablePassthrough()
)
final_chain=RunnableSequence(repo_gen,Branch)
print(final_chain.invoke({"topic":"Pak vs India"}))
