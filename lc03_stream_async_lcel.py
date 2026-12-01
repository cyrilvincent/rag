import asyncio
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
import dotenv

dotenv.load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
prompt = ChatPromptTemplate.from_template("Explique {sujet} en une phrase.")
chain = prompt | llm | StrOutputParser()


async def main():
    await batch()
    await stream()


# 1. On déclare une fonction asynchrone
async def batch():
    # Appel par lots asynchrone avec 'await' et '.abatch()'
    resultats_batch = await chain.abatch([{"sujet": "un token"}, {"sujet": "le cosinus"}])
    print("Résultats du batch :", resultats_batch)


async def stream():
    print("\nRésultat du stream :")
    # Streaming asynchrone avec 'async for' et '.astream()'
    async for chunk in chain.astream({"sujet": "un token"}):
        print(chunk, end="", flush=True)

# 2. Point d'entrée pour lancer la boucle asynchrone dans un script .py
if __name__ == "__main__":
    asyncio.run(main())
