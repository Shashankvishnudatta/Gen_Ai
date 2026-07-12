#Runnable parallel in this we can run llms in parallel and get the result in a dictionary format . For this we will use RunnableParallel class and pass the dictionary of RunnableSequence to it. Each RunnableSequence will have a prompt, model and output parser. The result will be in a dictionary format with the keys as the names of the RunnableSequence and values as the output of the model.




from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel

prompt1=PromptTemplate(
    template="generate a tweet about {topic}",
    input_variables=["topic"]
)
prompt2=PromptTemplate(
    template="generate a linkedin post about {topic}",
    input_variables=["topic"]
)

llm=HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-4-Scout-17B-16E-Instruct",
    task="text-generation"
)
model=ChatHuggingFace(llm=llm)
parser=StrOutputParser()

parallel_chain=RunnableParallel({
    "tweet": RunnableSequence(prompt1,model,parser),
    "linkedin": RunnableSequence(prompt2,model,parser)
})

result= parallel_chain.invoke({"topic":"AI in healthcare"})
print(result)