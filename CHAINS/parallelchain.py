from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel
llm1= HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-4-Scout-17B-16E-Instruct",
    task="text-generation"
)
model1=ChatHuggingFace(llm=llm1)
llm2= HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3.6-35B-A3B",
    task="text-generation"
)
model2=ChatHuggingFace(llm=llm2)
 
prompt1= PromptTemplate(
    template="Generate a short and simple notes from the following text: \n {text}",
    input_variables=["text"]
)
prompt2= PromptTemplate(
    template="Generate 5 short questions answers from the following text: \n {text}",
    input_variables=["text"]
)
prompt3= PromptTemplate(
    template="merge the following notes and quiz into a single text: \n Notes: {notes} \n Questions Answers: {quiz}",
    input_variables=["notes","quiz"]
)
parser= StrOutputParser()

parallel_chain = RunnableParallel({
    'notes':prompt1|model1|parser,
    'quiz':prompt2|model2|parser
}
)
merge_chain=prompt3|model1|parser

chain=parallel_chain|merge_chain
text="""Documentation on the Phenomenon of Love: Biological, Psychological, and Sociological PerspectivesDocument Status: FinalDate: May 25, 2026Subject: Scientific and Social Analysis of Human Bonding1. Executive SummaryLove is a complex, multifaceted phenomenon characterized by deep affection, intense attraction, and emotional attachment. While often perceived as a purely emotional or spiritual experience, scientific literature defines love as a vital biological drive and a set of behaviors designed to foster social bonding, reproduction, and nurturing. This document explores the neurobiological mechanisms, psychological structures, and sociological dimensions of love.2. The Biological and Chemical Basis of LoveResearch suggests that love is an emergent property of an ancient cocktail of neurotransmitters and hormones. It is commonly categorized into three distinct, yet overlapping, stages, each managed by different chemical profiles:2.1. The Three Stages of LoveLust (Erotic Desire): Driven by testosterone and estrogen.Attraction (Romantic Love): Fueled by dopamine, norepinephrine, and lower levels of serotonin.Attachment (Long-term Bonding): Facilitated by oxytocin and vasopressin.2.2. Key Chemical AgentsDopamine: Associated with the reward system, producing euphoria and intense craving.Norepinephrine: Triggers physical sensations of love, including racing hearts, sweating, and increased energy.Oxytocin: Known as the "love hormone" or "cuddle hormone," it promotes trust and bonding.Serotonin: Reduced levels of serotonin are associated with the obsessive thinking often experienced in early romantic love.3. The Psychology of LovePsychological studies focus on the emotional and cognitive aspects of attachment.3.1. Sternberg’s Triangular Theory of LoveDr. Robert Sternberg (1986) proposed that love consists of three interacting components:Intimacy: Feelings of closeness, connectedness, and bondedness.Passion: Drives leading to romance, physical attraction, and sexual consummation.Commitment: The decision to remain with another and shared plans for the future.These three components form different types of love, culminating in Consummate Love (a balance of all three).3.2. Types of LoveRomantic Love: High intimacy and passion, low commitment (early stages).Companionate Love: High intimacy and commitment, low passion (deep friendship/long-term marriage).Agape: Altruistic, selfless love.Storge: Compassionate, friendship-based love.4. Sociological and Cultural PerspectivesSociology examines how social structures, norms, and institutions define the understanding of love.Social Function: Love acts as a binding force, integrating individuals into the broader society, particularly through the institution of the family.Cultural Context: The experience of romantic love varies across cultures and history, with the modern concept of "love marriages" being a relatively recent development.Social Selection: Research indicates that individuals often display "matching" behaviors, choosing partners with similar education, physical attractiveness, and socioeconomic status.5. The Role of Love in Human HealthSustained love, particularly in the form of secure attachment, has significant health benefits, acting as a buffer against stress.Physiological Impact: Positive, consistent affection reduces cortisol (stress hormone) and cholesterol levels.Long-Term Health: Secure attachments (e.g., in long-term marriages) are linked with improved immunity, better sleep, and potentially longer life.6. ConclusionLove is both a deeply personal experience and a complex, hard-wired evolutionary mechanism. It combines physiological, psychological, and social factors to drive human beings toward connection and survival. Understanding love as a combination of chemical rewards and intentional, long-term commitment allows for a better understanding of human behavior and relationship stability.References The Psychology (and Biology) of Love - Denver Psychotherapy Group Biology of love presentation - Slideshare The Psychology Behind Love and Romance - South University Love Definition | What Is Love - Greater Good Science Center Love and the Brain | Harvard Medical School Theorising love in sociological thought: Classical contributions - ResearchGate Sociological Perspective On Love : The Ideology Of Love - Bartleby.com"""

res = chain.invoke({'text':text})
print(res)