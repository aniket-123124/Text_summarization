import streamlit as st
from backend import extract_text , load_model , smart_summarize

st.set_page_config(page_title = "Universal Summarizer Chatbot" ,  layout = "centered")
st.title("Universal Summarizer Chatbot")

@st.cache_resource
def get_model():
    return load_model()

get_model()

if "message" not in st.session_state:
    st.session_state.messages = []
if "doc_text" not in st.session_state:
    st.session_state.doc_text = ""
if "doc_mode" not in st.session_state:
    st.session_state.doc_mode = "general"


with st.sidebar:
    st.header("Upload Any File")
    uploaded_file = st.file_uploader(
        "Supported: TXT , PDF , DOCX , CSV , XLSX , SQL , DB , PNG , JPG",
        type=["txt", "md", "pdf", "docx", "csv", "xlsx", "xls", "sql", "db", "sqlite", "png", "jpg", "jpeg", "webp"]
    )
    if uploaded_file and st.button ("Process & Summarize File"):
        with st.spinner("Extracting text and summarizing..."):
            try:
                text , mode = extract_text(uploaded_file)
                st.session_state.doc_text = text
                st.session_state.doc_mode = mode
                summary = smart_summarize(text , mode = mode)

                st.session_state.messages.append({"role": "user", "content": f"Uploaded file: **{uploaded_file.name}**"})  
                st.session_state.messages.append({"role": "assistant", "content": summary})
            except Exception as e:
                st.error(f"Error processing file: {e}")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input for pasted text or follow-up instructions
if prompt := st.chat_input("Paste text to summarize, or ask to shorten/reformat the uploaded file..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # If user pasted long text directly, summarize that; else use uploaded doc context
            if len(prompt.split()) > 30 or not st.session_state.doc_text:
                response = smart_summarize(prompt, mode="general")
            else:
                response = smart_summarize(
                    st.session_state.doc_text,
                    mode=st.session_state.doc_mode,
                    user_instruction=prompt
                )
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})