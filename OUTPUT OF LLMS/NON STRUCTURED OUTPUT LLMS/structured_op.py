from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()

from langchain.output_parsers import StructuredOutputParser, ResponseSchema
from langchain.prompts import PromptTemplate

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-4-Scout-17B-16E-Instruct",
    task="text-generation"
)
model = ChatHuggingFace(llm=llm)

schema = [
    ResponseSchema(name="name", description="the name of the character"),
    ResponseSchema(name="age", description="the age of the character"),
    ResponseSchema(name="gender", description="the gender of the character")
]

parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template="I want name, age and gender of a fictional character.\n{format_instructions}",
    input_variables=[],
    partial_variables={'format_instructions': parser.get_format_instructions()}
)

chain = template | model | parser
result = chain.invoke({})
print(result)
