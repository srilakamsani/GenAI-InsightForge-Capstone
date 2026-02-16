import streamlit as st
import pandas as pd
import os
from modules.analyzer import run_business_analysis
from modules.rag_engine import get_hybrid_retriever, create_hybrid_rag_chain

st.set_page_config(page_title="InsightForge AI", layout="wide")

st.title("🤖 AI Business Assistant")
st.markdown("---")

# --- Step 1: Initialize Session State (The Fix for your AttributeError) ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Step 2: Get Analysis Context ---
@st.cache_data
def get_analysis_context():
    try:
        # Ensure path is correct relative to root
        df = pd.read_csv("Dataset/sales_data.csv")
        summary, _, _ = run_business_analysis(df)
        return summary
    except Exception as e:
        return f"Note: Dashboard summary unavailable. Using raw document retrieval only."

dashboard_summary = get_analysis_context()

# --- Step 3: RAG System Setup (Sidebar) ---
with st.sidebar:
    st.header("Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload Business Data (PDF/CSV)", 
        type=['pdf', 'csv'], 
        accept_multiple_files=True
    )
    
    # Only re-initialize if the chain is missing OR new files are uploaded
    if "rag_chain" not in st.session_state or uploaded_files:
        with st.spinner("Syncing Knowledge Base..."):
            retriever = get_hybrid_retriever(uploaded_files)
            # Injecting the summary into the chain here
            st.session_state.rag_chain = create_hybrid_rag_chain(retriever, dashboard_summary)
        st.success("Knowledge Base Ready!")

# --- Step 4: Display Chat History ---
# This ensures the user sees the conversation flow
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Step 5: Chat Logic & Insight Generation ---
if prompt := st.chat_input("Ask about sales trends or demographics..."):
    # Add user message to state
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if "rag_chain" in st.session_state:
        with st.chat_message("assistant"):
            with st.spinner("Consulting Dataset..."):
                # Call the chain
                result = st.session_state.rag_chain.invoke({"question": prompt})
                answer = result['answer']
                
                # Source Attribution logic
                source_docs = result.get('source_documents', [])
                sources = {os.path.basename(doc.metadata.get('source', 'Unknown')) for doc in source_docs}
                
                # Clean up display
                source_text = ", ".join(sources) if sources else "Internal Dashboard Summary"
                full_response = f"{answer}\n\n**Sources:** {source_text}"
                
                st.markdown(full_response)
            
            # Save assistant response to state
            st.session_state.messages.append({"role": "assistant", "content": full_response})
    else:
        st.error("RAG Chain not initialized. Please check your Dataset folder or upload a file.")