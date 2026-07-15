from transformers import pipeline
import gradio as gr


# Load the pretrained Hugging Face summarization model
summarizer = pipeline(
    "summarization",
    model="sshleifer/distilbart-cnn-12-6"
)


def summarize_text(user_text):
    user_text = user_text.strip()

    if not user_text:
        return "Please enter some text to summarize.", "No text entered."

    original_word_count = len(user_text.split())

    if original_word_count < 40:
        return (
            "Please enter a longer passage of at least 40 words.",
            f"Original text: {original_word_count} words"
        )

    try:
        max_summary_length = min(
            130,
            max(40, original_word_count // 2)
        )

        min_summary_length = min(
            30,
            max(10, original_word_count // 5)
        )

        result = summarizer(
            user_text,
            max_length=max_summary_length,
            min_length=min_summary_length,
            do_sample=False,
            truncation=True
        )

        generated_summary = result[0]["summary_text"]
        summary_word_count = len(generated_summary.split())

        reduction = round(
            (
                (original_word_count - summary_word_count)
                / original_word_count
            ) * 100,
            1
        )

        statistics = (
            f"**Original text:** {original_word_count} words  \n"
            f"**Generated summary:** {summary_word_count} words  \n"
            f"**Text reduction:** {reduction}%"
        )

        return generated_summary, statistics

    except Exception as error:
        return (
            f"An error occurred while generating the summary: {error}",
            "Please try a shorter passage."
        )


def clear_application():
    return "", "", "Enter text and click Summarize to view statistics."


with gr.Blocks(
    title="AI Text Summarizer",
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown(
        """
# 📝 AI Text Summarizer

### Generate concise summaries from long documents using Hugging Face Transformers.

Paste an article, report, lecture note, research passage, or other long
text into the input box. Then click **Summarize** to generate a shorter
version containing the main ideas.
"""
    )

    with gr.Row():
        input_text = gr.Textbox(
            label="📄 Input Text",
            lines=14,
            placeholder="Paste a passage containing at least 40 words here..."
        )

        output_text = gr.Textbox(
            label="📝 Generated Summary",
            lines=14,
            interactive=False
        )

    statistics_output = gr.Markdown(
        "Enter text and click Summarize to view statistics."
    )

    with gr.Row():
        summarize_button = gr.Button(
            "✨ Summarize",
            variant="primary"
        )

        clear_button = gr.Button(
            "🗑️ Clear"
        )

    summarize_button.click(
        fn=summarize_text,
        inputs=input_text,
        outputs=[output_text, statistics_output]
    )

    clear_button.click(
        fn=clear_application,
        outputs=[
            input_text,
            output_text,
            statistics_output
        ]
    )

    gr.Markdown(
        """
---
**Created by Morris Boadu**  
*Generative AI Portfolio Project*

**Model:** `sshleifer/distilbart-cnn-12-6`  
**Model source:** Hugging Face
"""
    )


if __name__ == "__main__":
    demo.launch()