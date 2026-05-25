from langchain_core.prompts import PromptTemplate

#template
template= PromptTemplate(
    template="""
    please summarize the research paper in 10 lines with strict mode on  "{text}"
    1. include all the mathematical equations in the paper
    2. include all the tables in the paper
    """,
    input_variables=["text"],
    validate_template=True
)
template.save("prompt_template.json")


#WE GENERATE A TEMPLATE JSON SO IT CAN BE USED IN FUTURE WITHOUT REWRITING IT
