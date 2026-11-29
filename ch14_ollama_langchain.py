from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatOllama(
    model="ministral-3",                  # le nom exact affiché par `ollama list`
    base_url="http://localhost:11434",    # c'est déjà la valeur par défaut
    temperature=0,
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Traduis ce texte du français vers {language}"),
    ("human", "{text}"),
])

chain = prompt | llm | StrOutputParser()

chain.invoke({"language": "italien", "text": "Salut, je m'appelle Cyril"})