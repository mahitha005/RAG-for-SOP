import google.generativeai as genai

genai.configure(api_key="AIzaSyC-Jo-iXJGWNlq7CrL4EdaQDg_MOQjzFxk")

models = genai.list_models()

for m in models:
    if "generateContent" in m.supported_generation_methods:
        print(m.name)
