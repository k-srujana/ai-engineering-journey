import os
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()
client = genai.Client()

# Automatically try these models in order if one hits a 503 spike
CANDIDATE_MODELS = [
    "gemini-4-helium",
    "gemini-4-hydrogen",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
]

def ask_model(contents, config=None):
    last_error = None
    for model_name in CANDIDATE_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            return model_name, response
        except errors.ServerError as e:
            print(f"[Skipping {model_name}: temporary 503 spike]")
            last_error = e
    raise last_error


print("\n--- TEST 1: STATELESS API (Memory Check) ---")
used_model, res1 = ask_model("Hi, my name is Srujana and I am learning AI Engineering.")
print(f"(Used model: {used_model})")
print("Call 1 Reply:", res1.text.strip())

used_model, res2 = ask_model("What is my name?")
print("Call 2 Reply (No History):", res2.text.strip())


print("\n--- TEST 2: TEMPERATURE 0.0 vs 1.0 ---")
prompt = "Give me one short catchy Instagram hook for a home cooking reel."

for i in range(2):
    _, r_zero = ask_model(prompt, config=types.GenerateContentConfig(temperature=0.0))
    print(f"Temp 0.0 (Run {i+1}):", r_zero.text.strip())

for i in range(2):
    _, r_one = ask_model(prompt, config=types.GenerateContentConfig(temperature=1.0))
    print(f"Temp 1.0 (Run {i+1}):", r_one.text.strip())


print("\n--- TEST 3: TOKEN USAGE METADATA ---")
if hasattr(r_one, "usage_metadata") and r_one.usage_metadata:
    print(f"Input tokens:  {r_one.usage_metadata.prompt_token_count}")
    print(f"Output tokens: {r_one.usage_metadata.candidates_token_count}")
    print(f"Total tokens:  {r_one.usage_metadata.total_token_count}")