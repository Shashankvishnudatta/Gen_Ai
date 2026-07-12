from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough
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
joke_gen_chain=RunnableSequence(prompt1,model,parser)
parallel_chain=RunnableParallel({
    "joke":RunnablePassthrough(),
    "explanation":RunnableSequence(prompt2,model,parser)
})
final_chain=RunnableSequence(joke_gen_chain,parallel_chain)
print(final_chain.invoke({'topic':'love'}))
