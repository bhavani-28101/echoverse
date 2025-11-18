# echoverse_app.py
import streamlit as st
from PIL import Image
import io
import base64
import openai
from googletrans import Translator
from gtts import gTTS
import tempfile
import os
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch

# ========== CONFIG ==========
openai.api_key = "YOUR_OPENAI_API_KEY"

# BLIP model for image captioning
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

translator = Translator()

st.set_page_config(page_title="EchoVerse AI", layout="wide")

# ========== SIDEBAR ==========
st.sidebar.title("EchoVerse AI Features")
feature = st.sidebar.radio("Choose a Feature", 
    ["Chatbot", "Language Translation", "Image Analysis & Q&A", "Tone-Adaptive Text Rewrite", "Text-to-Speech"])

st.title("EchoVerse AI - Multimodal Audiobook & AI Assistant")
st.markdown("Create audio, get translations, image insights, and more!")

# ========== CHATBOT ==========
if feature == "Chatbot":
    st.subheader("Ask Anything")
    user_input = st.text_area("Type your question here:")
    if st.button("Submit"):
        if user_input.strip():
            response = openai.ChatCompletion.create(
                model="gpt-4",
                messages=[{"role":"user", "content":user_input}]
            )
            answer = response['choices'][0]['message']['content']
            st.markdown(f"*EchoVerse:* {answer}")

# ========== LANGUAGE TRANSLATION ==========
elif feature == "Language Translation":
    st.subheader("Translate Text")
    text = st.text_area("Enter text to translate:")
    target_lang = st.selectbox("Target Language", ["en", "hi", "es", "fr", "de", "zh-cn"])
    if st.button("Translate"):
        if text.strip():
            translated = translator.translate(text, dest=target_lang)
            st.success(translated.text)

# ========== IMAGE ANALYSIS & Q&A ==========
elif feature == "Image Analysis & Q&A":
    st.subheader("Upload an Image")
    uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)
        
        # Image caption
        inputs = processor(images=image, return_tensors="pt")
        out = model.generate(**inputs)
        caption = processor.decode(out[0], skip_special_tokens=True)
        st.markdown(f"*Caption:* {caption}")
        
        # Optional user Q&A about image
        question = st.text_input("Ask about the image:")
        if st.button("Get Answer about Image"):
            if question.strip():
                prompt = f"Image description: {caption}\nQuestion: {question}\nAnswer:"
                response = openai.Completion.create(
                    engine="text-davinci-003",
                    prompt=prompt,
                    max_tokens=150
                )
                st.markdown(f"*Answer:* {response.choices[0].text.strip()}")

# ========== TONE-ADAPTIVE TEXT REWRITE ==========
elif feature == "Tone-Adaptive Text Rewrite":
    st.subheader("Rewrite Text in Different Tone")
    text = st.text_area("Enter text:")
    tone = st.selectbox("Select Tone", ["Neutral", "Suspenseful", "Inspiring"])
    if st.button("Rewrite"):
        if text.strip():
            prompt = f"Rewrite the following text in a {tone} tone, keeping original meaning:\n{text}"
            response = openai.Completion.create(
                engine="text-davinci-003",
                prompt=prompt,
                max_tokens=500
            )
            rewritten_text = response.choices[0].text.strip()
            st.markdown("*Original Text:*")
            st.write(text)
            st.markdown("*Rewritten Text:*")
            st.write(rewritten_text)

# ========== TEXT-TO-SPEECH ==========
elif feature == "Text-to-Speech":
    st.subheader("Convert Text to Audio")
    text = st.text_area("Enter text to convert to speech:")
    voice = st.selectbox("Select Voice", ["Default"])
    if st.button("Generate Audio"):
        if text.strip():
            tts = gTTS(text)
            tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            tts.save(tmp_file.name)
            
            # Play audio
            audio_file = open(tmp_file.name, "rb")
            audio_bytes = audio_file.read()
            st.audio(audio_bytes, format="audio/mp3")
            
            # Download link
            b64 = base64.b64encode(audio_bytes).decode()
            st.markdown(f"[Download Audio](data:audio/mp3;base64,{b64})")
            os.unlink(tmp_file.name)