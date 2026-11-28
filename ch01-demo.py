import sys
import langchain
import openai
import dotenv
import os

print(sys.version, langchain.__version__, openai.__version__)
dotenv.load_dotenv()
print(os.getenv("MISTRAL_API_KEY"))
print(os.getenv("OPENAI_API_KEY"))
