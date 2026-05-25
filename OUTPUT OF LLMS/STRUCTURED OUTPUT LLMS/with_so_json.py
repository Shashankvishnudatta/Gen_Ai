from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from typing import TypedDict, Annotated, Optional
from pydantic import BaseModel, Field

# PYDANTIC IS SIMILAR TO TYPEDDICT BUT WITH MORE FEATURES LIKE NESTED SCHEMAS, VALIDATION, ETC.

from dotenv import load_dotenv
load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-4-Scout-17B-16E-Instruct",
    task="text-generation"  
)
model = ChatHuggingFace(llm=llm)

#schema
json_scheme = {
    "keywords": {
        "type": "array",
        "description": "The keywords that best describe the review"
    },
    "summary": {
        "type": "string",
        "description": "A brief summary of the review"
    },
    "semantic": {
        "type": "string",
        "description": "The semantic sentiment of the review"
    },
    "pros": {
        "type": "array",
        "description": "The pros of the review"
    },
    "cons": {
        "type": "array",
        "description": "The cons of the review"
    }
}

structured_model=model.with_structured_output(method="json", schema=json_scheme)

result = structured_model.invoke("""In general, Samsung is a company whose phones I would recommend.
Samsung, IMO, is the company that gives the best combination of good spec at a decent price, and also gives a fair amount of software features, while also keeping clean UI.

And well, I also consider the Galaxy S23 Ultra to be the absolute best phone in the market today.

HOWEVER - Please, ask questions with more information about your budget, and preferences.
As I said, I believe the S23 Ultra is the world’s best phone, but at the same time, I also feel that the Galaxy S23 FE is worse than its own predecessor, the S21 FE.
Some phones like Galaxy M34, S21 FE do pose a great value proposition, and are worth considering for most people, but Samsung also makes phones like the Galaxy A54, which is not only overpriced, but also costlier than the Galaxy S23, which it can’t compete with.

There never are universal answers.""")

print(result)