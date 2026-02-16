import streamlit as st
from langchain.evaluation.qa import QAEvalChain
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

# Load API Key
load_dotenv()

st.set_page_config(page_title="InsightForge | Evaluation", layout="wide")

st.title("🧪 Model Evaluation & Accuracy Audit")
st.markdown("""
This module performs an **LLM-on-LLM** evaluation. 
It compares the AI Assistant's responses against established **Ground Truth** answers 
to ensure the RAG system is providing accurate business insights.
""")

# 1. Define Ground Truth Examples
# These are the "Gold Standard" answers based on your CSV data
examples = [
    {
        "query": "Which is the best performing month", 
        "answer": "The best performing month in terms of sales is April 2028."
    },
    {
        "query": "Which is the average sale amount?", 
        "answer": "The average sale is $553.29 based on the dataset."
    },
    {
        "query": "What is the top performing product?",
        "answer": "The top product is Widget A based on total volume."
    }
]

# 2. Define the AI's "Predictions" 
# (In a live production app, these would come dynamically from your rag_engine.py)
predictions = [
    {"result": "The best performing month in terms of sales is April 2028."},
    {"result": "Based on the data, the average sale is $553.29."},
    {"result": "The best selling item is Widget B."} # Intentionally different to test the evaluator
]

if st.button("🚀 Run Accuracy Audit"):
    if not os.getenv("OPENAI_API_KEY"):
        st.error("Please set your OPENAI_API_KEY in the .env file.")
    else:
        with st.spinner("Evaluating responses..."):
            # Initialize the Evaluator LLM
            llm = ChatOpenAI(model_name="gpt-4o", temperature=0)
            eval_chain = QAEvalChain.from_llm(llm)
            
            # RUN THE EVALUATION
            graded_outputs = eval_chain.evaluate(
                examples, 
                predictions, 
                question_key="query", 
                prediction_key="result"
            )

            # 3. Display the Results in a Professional Layout
            st.divider()
            for i, (eg, pred, grade) in enumerate(zip(examples, predictions, graded_outputs)):
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.write(f"### Test Case {i+1}")
                    st.write(f"**Question:** {eg['query']}")
                    st.info(f"**Ground Truth:** {eg['answer']}")
                    st.warning(f"**AI Prediction:** {pred['result']}")
                
                with col2:
                    st.write("### Result")
                    # Check the grade (it usually returns 'CORRECT' or 'INCORRECT')
                    verdict = grade['results'].strip()
                    if "CORRECT" in verdict.upper():
                        st.success(f"✅ {verdict}")
                    else:
                        st.error(f"❌ {verdict}")
                st.divider()

            st.balloons()