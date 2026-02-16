import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader, CSVLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate

load_dotenv()

def get_llm():
    """Initializes the LLM with consistent settings."""
    return ChatOpenAI(model="gpt-4o", temperature=0)

def get_hybrid_retriever(uploaded_files=None):
    """
    Combines local folder data and dynamic user uploads into a 
    single FAISS vector store.
    """
    all_docs = []

    # 1. Load from local 'Dataset' directory
    if os.path.exists('Dataset'):
        # Map extensions to specific loaders
        loaders = {
            ".pdf": PyPDFLoader,
            ".csv": CSVLoader
        }
        for ext, loader_cls in loaders.items():
            loader = DirectoryLoader(
                'Dataset/', 
                glob=f"**/*{ext}", 
                loader_cls=loader_cls
            )
            all_docs.extend(loader.load())

    # 2. Handle dynamic uploads (e.g., from Streamlit or Flask)
    if uploaded_files:
        for uploaded_file in uploaded_files:
            temp_path = f"temp_{uploaded_file.name}"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            loader = PyPDFLoader(temp_path) if temp_path.endswith('.pdf') else CSVLoader(temp_path)
            all_docs.extend(loader.load())
            os.remove(temp_path)  # Cleanup

    # 3. Process and Index
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    splits = text_splitter.split_documents(all_docs)
    
    vectorstore = FAISS.from_documents(splits, OpenAIEmbeddings())
    
    # Vital for attribution: enables returning the original chunks used for the answer
    return vectorstore.as_retriever(search_kwargs={"k": 3})

def create_hybrid_rag_chain(retriever, dashboard_summary=""):
    """
    Creates a conversational chain with a custom BI Persona 
    and source document retrieval.
    """
    # Step 1: Memory to retain context
    memory = ConversationBufferMemory(
        memory_key="chat_history", 
        return_messages=True,
        output_key="answer" # Required when return_source_documents=True
    )

    # Step 2: Custom Prompt Template (The "Persona")
    template = f"""You are a professional BI Assistant. 
    Here is a pre-calculated summary of the business metrics:
    {dashboard_summary}
    Use the summary above AND the following pieces of context from the documents 
    to answer the question. If the summary contains the answer, prioritize it.
    
    Context: {{context}}
    Chat History: {{chat_history}}
    Question: {{question}}
    
    Helpful and Professional Answer:"""
    
    QA_PROMPT = PromptTemplate.from_template(template)

    # Step 3: Final Chain Construction
    return ConversationalRetrievalChain.from_llm(
        llm=get_llm(),
        retriever=retriever,
        memory=memory,
        return_source_documents=True, # For attribution
        combine_docs_chain_kwargs={"prompt": QA_PROMPT}
    )

# --- Usage Example ---
# retriever = get_hybrid_retriever(uploaded_files=[])
# rag_chain = create_hybrid_rag_chain(retriever)
# response = rag_chain.invoke({"question": "What are the sales trends?"})
# print(response['answer'])
# print(response['source_documents']) # See the "receipts"