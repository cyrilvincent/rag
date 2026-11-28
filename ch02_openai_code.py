from openai import OpenAI
import os
import dotenv

dotenv.load_dotenv()

with open("ch02_openai_service.py") as f:
    text = f.read()

client = OpenAI()

completion = client.chat.completions.create(model="gpt-5.6-luna",
    messages=[
        {"role": "system", "content": "Ajoute des commentaires docstrings dans ce code Python"},
        {"role": "user", "content": text}
    ]
)

res = completion.choices[0].message
print(res.content)
