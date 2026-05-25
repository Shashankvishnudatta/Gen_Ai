from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

llm= HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-4-Scout-17B-16E-Instruct",
    task="text-generation"
)
model = ChatHuggingFace(llm=llm)

# 1st prompt

template1= PromptTemplate(
    template="I want a detailed report on the {topic} topic",
    input_variables=["topic"]
)

# 2nd prompt
template2 = PromptTemplate(
    template="Write a 5 line summary of the following text: {text}",
    input_variables=['text']
)

parser= StrOutputParser()

chain = template1 | model | parser |template2|model|parser

result =chain.invoke({'topic': 'human reproduction'})
print(result)