from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from sympy import field
load_dotenv()
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

llm= HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-4-Scout-17B-16E-Instruct",
    task="text-generation"
)
model = ChatHuggingFace(llm=llm)

class Person(BaseModel):
    name: str = Field(description="name of person")
    age: int = Field(gt=17, description="age of person")
    city: str = Field(description="city of person")


parser=PydanticOutputParser(pydantic_object=Person)

template= PromptTemplate(
    template="i want name, age and city of a fictional {place} person \n {format_instructions}",
    input_variables=["place"],
    partial_variables={'format_instructions': parser.get_format_instructions()}
)

chain =template | model |parser
result= chain.invoke({"place":"hyderabad"})
print(result)

