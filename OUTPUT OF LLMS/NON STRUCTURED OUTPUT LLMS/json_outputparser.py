from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser 

# Load Llama 4
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-4-Scout-17B-16E-Instruct",  # or Maverick
    task="text-generation"  
)
model = ChatHuggingFace(llm=llm)

# Use JSON parser
parser = JsonOutputParser()

# Prompt with format instructions
template1 = PromptTemplate(
    template="I want name, age and gender of a fictional character.\n{format_instructions}",
    input_variables=[],
    partial_variables={'format_instructions': parser.get_format_instructions()}
)

#prompt = template1.format() 
# result = model.invoke(prompt)
#parsed_result = parser.parse(result.content)  # use parser, not parse
#print(parsed_result)

chain = template1|model|parser #besides the above we can use chains
result= chain.invoke({})
print(result)