from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch,RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-4-Scout-17B-16E-Instruct",
    task="text-generation"
)
model=ChatHuggingFace(llm=llm)
parser= StrOutputParser()

class feedback(BaseModel):
    sentiment: Literal['positive', 'negative'] = Field(description="give the sentiment of the feedback")


parser2= PydanticOutputParser(pydantic_object=feedback)
prompt1= PromptTemplate(
    template = """Classify the sentiment of the following feedback into positive or negative.
Feedback: {feedback}
Return ONLY a JSON object that matches this format:
{format_instructions}""",

    partial_variables={'format_instructions': parser2.get_format_instructions()},
    input_variables=["feedback"]
)
classifier1= prompt1|model|parser2
prompt2 = PromptTemplate(
    template='write an appropriate response to this positive feedback \n {feedback}',
    input_variables=['feedback']
)
prompt3= PromptTemplate(
    template="write an appropriate response to this negative feedback \n {feedback}",
    input_variables=['feedback']
)

branch_chain=RunnableBranch(
    #(conditon,chain) it is kind off if else if else statements
    (lambda x:x.sentiment=='positive',prompt2|model|parser),
    (lambda x:x.sentiment=='negative',prompt3|model|parser),
    RunnableLambda(lambda x: "could not find sentiment")
)
chain=classifier1|branch_chain
print(chain.invoke({'feedback':"I hate this product, it has changed my life!"}))
chain.get_graph().print_ascii()