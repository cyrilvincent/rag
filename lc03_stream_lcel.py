import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
import dotenv

dotenv.load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
prompt = ChatPromptTemplate.from_template("Explique {sujet} en une phrase.")
chain = prompt | llm | StrOutputParser()

# 1. On récupère et on affiche le résultat du batch
resultats_batch = chain.batch([{"sujet": "un token"}, {"sujet": "le cosinus"}])
print("Résultats du batch :", resultats_batch)

print("\nRésultat du stream :")
# 2. Affichage en streaming
for chunk in chain.stream({"sujet": "un token"}):
    print(chunk, end="", flush=True)
