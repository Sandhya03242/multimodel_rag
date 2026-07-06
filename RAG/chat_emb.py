from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client=OpenAI()

# conversation=client.chat.completions.create(
#     model="gpt-5-nano",
#     messages=[
#         {"role":"system","content":"You are a helpful assistant."},
#         {"role":"user","content":"what is the captial of France"}
#     ]
# )

# print(conversation.choices[0].message.content)


response=client.embeddings.create(
    input="what is the captial of France",
    model="text-embedding-3-small"
)

print(response)