import google.generativeai as genai
genai.configure(api_key="AIzaSyBCvotOT-1SztsApIJmWuBbEjJ_O69tak4")

models = genai.list_models()

for m in models:
    print(m.name)