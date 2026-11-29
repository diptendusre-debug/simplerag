import os
from groq import Groq
from dotenv import load_dotenv
import numpy as np
from sentence_transformers import SentenceTransformer

transformerModel=SentenceTransformer("all-MiniLM-L6-v2")
model="openai/gpt-oss-120b"
load_dotenv()
my_api_keys=os.getenv("GROQ_API_KEY")
if not my_api_keys:
    raise ValueError("API Key is not available")
client=Groq(api_key=my_api_keys)
def encoding(topic):
    return transformerModel.encode(topic)


def cosine_similarity(a,b):
    return np.dot(a,b)/(
        np.linalg.norm(a) * np.linalg.norm(b)
    )

def retieveQueryEncoding(a,b,documents):
    scores=[]
    for i,document in enumerate(b):
        score=cosine_similarity(a,document)
        scores.append((score,documents[i]))
    scores.sort(reverse=True)
    return scores[0]

def askllm(userQuery,context):
    sys_prompt=f"Answer in one line only the answer should be from the {context}.Do not hallucinate"
    systemMessage={
        "role": "system",
        "content":sys_prompt
    }
    userMessage={
        "role":"user",
        "content":userQuery
    }
    messages=[systemMessage,userMessage]
    response=client.chat.completions.create(model=model,messages=messages)
    return response.choices[0].message.content
    