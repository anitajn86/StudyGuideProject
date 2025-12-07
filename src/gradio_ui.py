# gradio_ui.py - CLEAN VERSION (NO CSS)
import gradio as gr
import time
from pathlib import Path
import sys

# Add src directory to path
sys.path.append(str(Path(__file__).parent))

# Import your RAG system
from src.llm_response import FinalRAGSystem

# Initialize system
rag_system = FinalRAGSystem()

def process_question(question):
    """Process question and return formatted answer"""
    if not question.strip():
        return "❌ Please enter a question!", "⏱️ Time: --"
    
    start_time = time.time()
    
    try:
        # Get answer from your system
        answer = rag_system.get_complete_answer(question, verbose=False)
        
        processing_time = time.time() - start_time
        
        # Simple metrics
        metrics = f"⏱️ Processing Time: {processing_time:.2f}s"
        
        return answer, metrics
        
    except Exception as e:
        error_msg = f"❌ Error: {str(e)}"
        return error_msg, "⏱️ Time: --"

# Create a clean interface with NO CSS
with gr.Blocks(title="Study Guide") as demo:
    # Simple header
    gr.Markdown("# 🎓 Study Guide ")
    gr.Markdown("### Your Intelligent Tutor for Data Structures, Algorithms and Computer Science Concepts")
    
    # Two column layout
    with gr.Row():
        # Left column - Input
        with gr.Column(scale=2):
            gr.Markdown("### What do you want to learn today?")
            question_input = gr.Textbox(
                label="",
                placeholder="E.g., What is a binary search tree? Explain linked lists...",
                lines=4
            )
            
            with gr.Row():
                submit_btn = gr.Button("Answer", variant="primary")
                clear_btn = gr.Button("Erase")
        
        # Right column - Metrics and Examples
        with gr.Column(scale=1):
            gr.Markdown("### 📊 Performance Metrics")
            metrics_display = gr.Textbox(
                label="",
                value="⏱️ Waiting for your question...",
                interactive=False
            )
            
            gr.Markdown("### 💡 Try These Examples")
            gr.Examples(
                examples=[
                    ["What is a binary search tree?"],
                    ["Explain linked lists"],
                    ["How do stacks work?"],
                    ["What are queues in programming?"],
                    ["Explain graph traversal algorithms"]
                ],
                inputs=[question_input],
                label="Click any example:",
                examples_per_page=5
            )
    
    # Answer section
    gr.Markdown("### Generated Answer with Resources")
    answer_output = gr.Markdown(
        value="""
        **👋 Welcome to Study Guide AI!**
        
        I'm here to help you understand data structures and algorithms. When you ask a question, I'll provide:
        
        1. **Clear explanations** of concepts
        2. **Practical examples** to illustrate key points
        3. **🎬 Video tutorials** for visual learning
        4. **📄 Articles** for in-depth reading
        5. **Useful resources** with links
        
        **Try asking:** "What is a binary search tree?" or "Explain linked lists"
        
        ---
        
        *Your answer with resources will appear here...*
        """
    )
    
    # Event handlers
    def on_submit(question):
        answer, metrics = process_question(question)
        return answer, metrics
    
    submit_btn.click(
        fn=on_submit,
        inputs=question_input,
        outputs=[answer_output, metrics_display]
    )
    
    def clear_all():
        return (
            "",  # Clear question
            "⏱️ Waiting for your question...",  # Reset metrics
            """
            **👋 Welcome to Study Guide AI!**
            
            I'm here to help you understand data structures and algorithms. When you ask a question, I'll provide:
            
            1. **Clear explanations** of concepts
            2. **Practical examples** to illustrate key points
            3. **🎬 Video tutorials** for visual learning
            4. **📄 Articles** for in-depth reading
            5. **Useful resources** with links
            
            **Try asking:** "What is a binary search tree?" or "Explain linked lists"
            
            ---
            
            *Your answer with resources will appear here...*
            """  # Reset answer
        )
    
    clear_btn.click(
        fn=clear_all,
        outputs=[question_input, metrics_display, answer_output]
    )
    
    # Allow Enter key submission
    question_input.submit(
        fn=on_submit,
        inputs=question_input,
        outputs=[answer_output, metrics_display]
    )
    
    # Simple footer
    gr.Markdown("---")
    gr.Markdown("🤖 Powered by RAG System • 📹 Videos & 📄 Articles • ⚡ Real-time Processing")

# Launch the app
if __name__ == "__main__":
    print("=" * 60)
    print("🚀 Starting Study Guide AI Assistant")
    print("=" * 60)
    print("\n📡 Initializing components...")
    print("✅ System ready!")
    print("\n📱 Opening web interface...")
    print("🌐 Please open http://localhost:7860 in your browser")
    print("=" * 60)
    
    try:
        demo.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            inbrowser=True,
            show_error=True
        )
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nTrying port 7861...")
        demo.launch(
            server_name="0.0.0.0",
            server_port=7861,
            share=False,
            inbrowser=True,
            show_error=True
        )