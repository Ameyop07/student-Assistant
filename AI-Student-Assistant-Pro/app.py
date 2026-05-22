from flask import Flask,render_template,request
import requests, os
from transformers import pipeline
app=Flask(__name__)

# Initialize the local AI pipeline
# We use TinyLlama as it is small enough to run locally without a GPU.
print("Loading local AI model (this may take a minute on first run)...")
try:
    generator = pipeline("text-generation", model="TinyLlama/TinyLlama-1.1B-Chat-v1.0", device=-1) # device=-1 forces CPU
except Exception as e:
    print(f"Failed to load model: {e}")
    generator = None

def ask_ai(prompt):
    if generator is None:
        return "Error: Local AI model failed to load."
    
    try:
        # Format for TinyLlama Chat
        messages = [
            {"role": "system", "content": "You are a helpful AI Student Assistant. Provide clear, helpful, and educational answers."},
            {"role": "user", "content": prompt},
        ]
        
        # We manually format the prompt since some pipelines might not handle chat templates perfectly out of the box
        formatted_prompt = f"<|system|>\nYou are a helpful AI Student Assistant. Provide clear, helpful, and educational answers.</s>\n<|user|>\n{prompt}</s>\n<|assistant|>\n"
        
        response = generator(formatted_prompt, max_new_tokens=256, temperature=0.7, do_sample=True)
        # Extract the assistant's reply part
        full_text = response[0]['generated_text']
        reply = full_text.split("<|assistant|>\n")[-1].strip()
        return reply
    except Exception as e:
        return f"Error generating response: {e}"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/ask',methods=['POST'])
def ask():
    prompt=request.form['prompt']
    reply=ask_ai(prompt)
    return render_template('index.html',reply=reply)

if __name__=="__main__":
    app.run(debug=True)
