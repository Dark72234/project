from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

llm = ChatOllama(model="llama3")

def get_answer(vector_db, query):
    retriever = vector_db.as_retriever()
    prompt = PromptTemplate.from_template(
        "Use the following context to answer the question.\n\nContext:\n{context}\n\nQuestion: {question}"
    )
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    sources = retriever.invoke(query)
    answer = chain.invoke(query)
    return answer, sources

def summarize_contract(chunks):
    selected_chunks = chunks[:5]
    # بناء prompt يدوي بدل load_summarize_chain
    prompt = PromptTemplate.from_template(
        "Summarize the following text:\n\n{text}"
    )
    chain = prompt | llm | StrOutputParser()
    combined_text = "\n\n".join([c.page_content for c in selected_chunks])
    return chain.invoke({"text": combined_text})

def evaluate_response(query, expected_keyword, vector_db):
    answer, sources = get_answer(vector_db, query)
    return {
        "query": query,
        "is_accurate": expected_keyword.lower() in answer.lower(),
        "has_sources": len(sources) > 0,
        "sources_count": len(sources)
    }