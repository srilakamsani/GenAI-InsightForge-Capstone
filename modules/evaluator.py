from langchain.evaluation.qa import QAEvalChain
from langchain_openai import ChatOpenAI

def evaluate_responses(examples, predictions):
    """
    Step 7: Apply QAEvalChain to assess performance and accuracy.
    'examples' contains: [{'query': '...', 'answer': '...'}]
    'predictions' contains: [{'query': '...', 'result': '...'}]
    """
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    eval_chain = QAEvalChain.from_llm(llm)
    
    graded_outputs = eval_chain.evaluate(
        examples, 
        predictions, 
        question_key="query", 
        prediction_key="result"
    )
    return graded_outputs