import streamlit as st
from generate import generate

st.title("✍️ Handwritten Text Generator")
start = st.text_input("Enter a start phrase:", "To be")
length = st.slider("Length", 50, 500, 200)

if st.button("Generate"):
    output = generate(start, length)
    st.text_area("Generated Text", output, height=300)
