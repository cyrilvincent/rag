from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = init_chat_model(
    "ollama:ministral-3:3b",              # nom exact affiché par `ollama list`
    base_url="http://localhost:11434",  # valeur par défaut, facultatif
    temperature=0,
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Traduis ce texte du français vers {language}"),
    ("human", "{text}"),
])

chain = prompt | llm | StrOutputParser()

result = chain.invoke({"language": "italien", "text": "Salut, je m'appelle Cyril"})

print(result)