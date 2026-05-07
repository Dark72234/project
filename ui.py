import gradio as gr
from ingestion import load_and_chunk, create_vector_store
from chains import get_answer, summarize_contract

chunks_cache = []
vector_db = None

def process_and_summarize(file):
    global chunks_cache, vector_db
    if file is None:
        return "برجاء رفع ملف أولاً."
    chunks_cache = load_and_chunk(file.name)
    vector_db = create_vector_store(chunks_cache)
    return summarize_contract(chunks_cache)

def chat_response(message, history):
    global vector_db
    if vector_db is None:
        return "عذراً، يجب رفع مستند أولاً."
    answer, sources = get_answer(vector_db, message)
    source_text = "\n\n**المصادر:**\n" + "\n".join(
        [f"- {doc.metadata.get('source', 'غير معروف')} (صفحة {doc.metadata.get('page', '?')})" for doc in sources]
    )
    return answer + source_text

with gr.Blocks() as demo:
    gr.Markdown("# 📄 Smart Contract Assistant (Ollama Edition)")

    with gr.Tab("1. Upload & Summary"):
        file_input = gr.File(label="Upload Contract (PDF/DOCX)")
        summarize_button = gr.Button("Generate Quick Summary")
        summary_output = gr.Textbox(label="Contract Summary", lines=10)
        summarize_button.click(process_and_summarize, inputs=[file_input], outputs=[summary_output])

    with gr.Tab("2. Chat with Assistant"):
        gr.ChatInterface(chat_response)

if __name__ == "__main__":
    demo.launch()