from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import streamlit as st
load_dotenv()
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    task="text-generation"
)
model = ChatHuggingFace(llm=llm)
st.header("Research Assistant")
prompt = st.text_input("Enter your prompt")

if st.button("summarize"):
    result = model.invoke(prompt)
    st.write(result.content)

#DYNAMIC PROMPT
# TILL NOW WE GAVE STATIC PROMPT TO THE MODEL, NOW WE WILL GIVE DYNAMIC PROMPT TO THE MODEL
# DYNAMIC PROMPT MEANS WE WILL GIVE THE PROMPT IN THE FORM OF A TEMPLATE
# FOR EXAMPLE, IF WE WANT TO SUMMARIZE A TEXT, THEN WE CAN GIVE THE PROMPT IN THE FORM OF A TEMPLATE LIKE THIS:
# "Summarize the following text: {text}"
# THEN WE CAN REPLACE THE {text} WITH THE ACTUAL TEXT THAT WE WANT TO SUMMARIZE
# THIS WAY WE CAN GIVE DYNAMIC PROMPT TO THE MODEL
# WE CAN USE THE STRING FORMAT METHOD TO REPLACE THE {text} WITH THE ACTUAL TEXT
# FOR EXAMPLE, IF WE WANT TO SUMMARIZE A TEXT, in frontend ui the user will enter the text that they want to summarize, then we can take that text and replace it in the prompt template and then give it to the model
# FOR EXAMPLE, IF THE USER ENTERS THE TEXT "The capital of France is Paris", THEN WE CAN REPLACE THE {text} IN THE PROMPT TEMPLATE WITH THE ACTUAL TEXT AND THEN GIVE IT TO THE MODEL
# the prompt template we can give a predefined prompt template like this:
# prompt_template = "Summarize the following text in 10 lines with strict mode on : {text}"                                                                                                                