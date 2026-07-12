from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda

def word_count(text):
    return len(text.split())

# Prompt
prompt = PromptTemplate(
    template="write joke about {topic}",
    input_variables=["topic"]
)

# HuggingFace endpoint with Groq provider
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-4-Scout-17B-16E-Instruct",
    task="conversational"   # ✅ Groq supports this
)

# Wrap in ChatHuggingFace so LangChain routes correctly
chat_model = ChatHuggingFace(llm=llm)

parser = StrOutputParser()

# Joke generation chain
joke_gen_chain = RunnableSequence(prompt, chat_model, parser)

# Parallel branch: joke passthrough + word count
parallel_chain = RunnableParallel({
    "joke": RunnablePassthrough(),
    "word_count": RunnableLambda(word_count)
})

# Final chain
final_chain = RunnableSequence(joke_gen_chain, parallel_chain)

print(final_chain.invoke({"topic": "love"}))
