"""Gradio entrypoint for Proofr CV-to-Founder matching + Email Drafting (local + HF ZeroGPU Space)."""

import spaces  # MUST be imported before torch / transformers / sentence_transformers / gradio on ZeroGPU
import os

import gradio as gr

from proofr.email_drafter import get_email_model
from proofr.embedder import get_embed_model
from proofr.service import handle_draft_email, handle_match_cv

# On ZeroGPU, preload both models at module scope so tensors are packed into ZeroGPU storage.
if os.getenv("SPACES_ZERO_GPU") == "1":
    get_embed_model()
    get_email_model()


@spaces.GPU(duration=30)
def match_cv(
    pdf_file: str | None,
    top_k: int = 10,
    min_score: float = 0.0,
    use_embedding: bool = True,
    sectors: str = "",
    company_names: str = "",
):
    """Gradio handler + ZeroGPU endpoint (`api_name='match_cv'`)."""
    return handle_match_cv(
        pdf_file=pdf_file,
        top_k=top_k,
        min_score=min_score,
        use_embedding=use_embedding,
        sectors=sectors,
        company_names=company_names,
    )


@spaces.GPU(duration=30)
def draft_email(
    profile_id: str,
    founder_id: str,
    tone: str = "concise",
    custom_note: str = "",
    sender_name: str = "",
):
    """Gradio handler + ZeroGPU endpoint (`api_name='draft_email'`)."""
    return handle_draft_email(
        profile_id=profile_id,
        founder_id=founder_id,
        tone=tone,
        custom_note=custom_note,
        sender_name=sender_name,
    )


with gr.Blocks(title="Proofr — CV to Founder Matcher") as demo:
    gr.Markdown(
        "# Proofr — Founder Matcher & Personalized Email Drafter\n"
        "Upload a CV (PDF) to match founders in MongoDB, then draft a personalized email using Qwen2.5-0.5B-Instruct."
    )

    with gr.Tab("Match CV to Founders"):
        with gr.Row():
            with gr.Column(scale=1):
                pdf_input = gr.File(
                    label="Upload CV (PDF)",
                    file_types=[".pdf"],
                    type="filepath",
                )
                top_k_input = gr.Slider(
                    minimum=1,
                    maximum=50,
                    value=10,
                    step=1,
                    label="Top K Founders",
                )
                min_score_input = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.0,
                    step=0.05,
                    label="Minimum Final Score",
                )
                use_embedding_input = gr.Checkbox(
                    value=True,
                    label="Use SentenceTransformer Semantic Matching",
                )
                sectors_input = gr.Textbox(
                    label="Sectors (comma-separated, optional)",
                    placeholder="fintech, saas, ai",
                )
                company_names_input = gr.Textbox(
                    label="Company Names (comma-separated, optional)",
                    placeholder="Razorpay, Zerodha",
                )
                match_btn = gr.Button("Match Founders", variant="primary")

            with gr.Column(scale=2):
                summary_output = gr.Markdown(label="Matched Founders Summary")
                json_output = gr.JSON(label="Match Result JSON")

        match_btn.click(
            fn=match_cv,
            inputs=[
                pdf_input,
                top_k_input,
                min_score_input,
                use_embedding_input,
                sectors_input,
                company_names_input,
            ],
            outputs=[json_output, summary_output],
            api_name="match_cv",
        )

    with gr.Tab("Draft Personalized Email"):
        with gr.Row():
            with gr.Column(scale=1):
                email_profile_id = gr.Textbox(
                    label="Profile ID",
                    placeholder="e.g. 0b5d52fa29a2425a",
                )
                email_founder_id = gr.Textbox(
                    label="Founder ID",
                    placeholder="e.g. fnd_ananya",
                )
                email_tone = gr.Dropdown(
                    choices=["concise", "warm", "technical"],
                    value="concise",
                    label="Tone",
                )
                email_sender_name = gr.Textbox(
                    label="Sender Name (optional)",
                    placeholder="Jane Doe",
                )
                email_custom_note = gr.Textbox(
                    label="Custom Note (optional)",
                    placeholder="Mention interest in backend engineering roles",
                    lines=2,
                )
                draft_btn = gr.Button("Generate Email Draft", variant="primary")

            with gr.Column(scale=2):
                email_preview = gr.Markdown(label="Email Draft Preview")
                email_json = gr.JSON(label="Email Draft JSON")

        draft_btn.click(
            fn=draft_email,
            inputs=[
                email_profile_id,
                email_founder_id,
                email_tone,
                email_custom_note,
                email_sender_name,
            ],
            outputs=[email_json, email_preview],
            api_name="draft_email",
        )


if __name__ == "__main__":
    demo.launch()
