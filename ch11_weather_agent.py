from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

def get_weather(city: str) -> str:
    """Donne la météo d'une ville."""
    return f"Il fait beau à {city}."

llm = init_chat_model("gpt-4o-mini", model_provider="openai")
agent = create_agent(llm, tools=[get_weather])
agent.invoke({"messages": [("user", "Météo à Grenoble ?")]})