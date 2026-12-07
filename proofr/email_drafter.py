"""Self-contained personalized email drafter using a small local LLM (Qwen2.5-0.5B-Instruct)."""

import json
import logging
import re
import threading
from typing import Any

from proofr.config import get_email_model_name, is_embed_offline
from proofr.matcher import FounderProfile

logger = logging.getLogger(__name__)

_llm_lock = threading.Lock()
_cached_tokenizer: Any = None
_cached_model: Any = None
_cached_model_name: str = ""


def get_email_model(model_name: str | None = None) -> tuple[Any, Any, str]:
    """Load and cache the small instruct LLM + tokenizer lazily (or eagerly on ZeroGPU)."""
    global _cached_tokenizer, _cached_model, _cached_model_name
    resolved = model_name or get_email_model_name()

    with _llm_lock:
        if _cached_model is not None and _cached_tokenizer is not None and _cached_model_name == resolved:
            return _cached_tokenizer, _cached_model, resolved

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kwargs: dict[str, Any] = {}
        if is_embed_offline():
            kwargs["local_files_only"] = True

        tokenizer = AutoTokenizer.from_pretrained(resolved, **kwargs)
        use_cuda = torch.cuda.is_available()
        dtype = torch.bfloat16 if use_cuda else torch.float32
        model = AutoModelForCausalLM.from_pretrained(resolved, dtype=dtype, **kwargs)
        if use_cuda:
            model = model.to("cuda")
        model.eval()

        _cached_tokenizer = tokenizer
        _cached_model = model
        _cached_model_name = resolved
        return _cached_tokenizer, _cached_model, resolved


def _summarize_list(values: list[str], limit: int = 6) -> str:
    cleaned = [str(v).strip() for v in values if str(v).strip()]
    return ", ".join(cleaned[:limit]) if cleaned else "None listed"


def build_email_prompt_messages(
    *,
    user_name: str,
    user_facts: dict[str, Any],
    founder: FounderProfile,
    evidence: list[str],
    tone: str = "concise",
    custom_note: str = "",
) -> list[dict[str, str]]:
    """Build grounded chat messages instructing the small LLM to output JSON {subject, body}."""
    system_msg = (
        "You write concise, genuine cold outreach emails from a job seeker to a startup founder. "
        "Use ONLY facts provided in the prompt. Never invent companies, degrees, or metrics. "
        "Address the founder by their first name (never write [Founder's Name] or [Your Contact Information]). "
        'Reply strictly with valid JSON containing two string keys: "subject" and "body". '
        "Keep the body under 110 words, natural, and specific."
    )

    overlap_text = "; ".join(evidence[:4]) if evidence else "Strong domain and skill alignment"
    roles_line = _summarize_list(list(user_facts.get("roles") or []), 3)
    projects_line = _summarize_list(list(user_facts.get("projects") or []), 2)
    user_msg = (
        f"Tone: {tone or 'concise'}\n"
        f"Sender name: {user_name or 'Candidate'}\n"
        f"Sender roles: {roles_line}\n"
        f"Sender skills: {_summarize_list(list(user_facts.get('skills') or []), 8)}\n"
        f"Sender experience/companies: {_summarize_list(list(user_facts.get('companies') or []), 5)}\n"
        f"Sender education: {_summarize_list(list(user_facts.get('education') or []), 3)}\n"
        f"Sender notable projects: {projects_line}\n"
        f"Sender interests: {_summarize_list(list(user_facts.get('interests') or []), 5)}\n\n"
        f"Founder name: {founder.full_name}\n"
        f"Founder role & company: {founder.role or 'Founder'} at {founder.company_name}\n"
        f"Company sector: {founder.sector or 'tech'}\n"
        f"Founder skills: {_summarize_list(founder.facts.skills, 6)}\n"
        f"Shared highlights: {overlap_text}\n"
    )
    if custom_note.strip():
        user_msg += f"Candidate extra note to include: {custom_note.strip()}\n"

    user_msg += '\nOutput JSON only: {"subject": "...", "body": "..."}'
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def parse_email_json(raw_text: str) -> tuple[str, str] | None:
    """Extract subject and body from model output JSON, tolerating markdown fences."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence_match:
        text = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", text, re.S)
        if brace_match:
            text = brace_match.group(0)

    try:
        data = json.loads(text, strict=False)
    except Exception:
        return None

    if not isinstance(data, dict):
        return None
    subject = str(data.get("subject") or "").strip()
    body = str(data.get("body") or "").strip()
    if len(subject) < 3 or len(body) < 20:
        return None
    return subject, body


def _clean_placeholders(text: str, founder_name: str) -> str:
    first_name = (founder_name or "there").split()[0]
    cleaned = re.sub(r"\[Founder(?:'s)? Name\]", first_name, text, flags=re.I)
    cleaned = re.sub(r"\n*\[Your (?:Contact Information|Name|Email)\]", "", cleaned, flags=re.I)
    return cleaned.strip()


def build_fallback_email(
    *,
    user_name: str,
    user_facts: dict[str, Any],
    founder: FounderProfile,
    evidence: list[str],
    custom_note: str = "",
) -> tuple[str, str]:
    """Deterministic grounded fallback if the small LLM outputs malformed JSON."""
    first_name = (founder.full_name or "there").split()[0]
    skills = [s for s in user_facts.get("skills", []) if s][:3]
    companies = [c for c in user_facts.get("companies", []) if c][:2]

    subject = f"Connecting on {founder.company_name}"
    if skills:
        subject = f"{skills[0]} builder interested in {founder.company_name}"

    lines = [f"Hi {first_name},", ""]
    intro = f"I've been following what you're building at {founder.company_name}"
    if founder.sector:
        intro += f" in {founder.sector}"
    intro += " and wanted to reach out."
    lines.append(intro)

    background_parts: list[str] = []
    if companies:
        background_parts.append(f"previously worked at {', '.join(companies)}")
    if skills:
        background_parts.append(f"work heavily with {', '.join(skills)}")
    if background_parts:
        lines.append(f"I {' and '.join(background_parts)}.")

    if evidence:
        clean_overlap = evidence[0].split(" (founder:")[0]
        lines.append(f"Our backgrounds overlap well ({clean_overlap}).")

    if custom_note.strip():
        lines.append(custom_note.strip())

    lines.extend(
        [
            "",
            f"Would love to connect for a quick chat if you're open to it.",
            "",
            f"Best,\n{user_name or 'Candidate'}",
        ]
    )
    return subject, "\n".join(lines)


def draft_personalized_email(
    *,
    user_name: str,
    user_facts: dict[str, Any],
    founder: FounderProfile,
    evidence: list[str],
    tone: str = "concise",
    custom_note: str = "",
) -> dict[str, Any]:
    """Generate a personalized email draft with Qwen2.5-0.5B-Instruct and safe fallback."""
    messages = build_email_prompt_messages(
        user_name=user_name,
        user_facts=user_facts,
        founder=founder,
        evidence=evidence,
        tone=tone,
        custom_note=custom_note,
    )

    used_fallback = False
    model_name = get_email_model_name()

    try:
        import torch

        tokenizer, model, model_name = get_email_model(model_name)
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=240,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True)
        parsed = parse_email_json(raw_output)
        if parsed is None:
            logger.warning("Email LLM output not valid JSON, using fallback: %r", raw_output[:300])
            used_fallback = True
            subject, body = build_fallback_email(
                user_name=user_name,
                user_facts=user_facts,
                founder=founder,
                evidence=evidence,
                custom_note=custom_note,
            )
        else:
            subject, body = parsed
            subject = _clean_placeholders(subject, founder.full_name)
            body = _clean_placeholders(body, founder.full_name)
    except Exception as exc:
        logger.warning("Email LLM generation failed, using fallback: %r", exc)
        used_fallback = True
        subject, body = build_fallback_email(
            user_name=user_name,
            user_facts=user_facts,
            founder=founder,
            evidence=evidence,
            custom_note=custom_note,
        )

    return {
        "subject": subject,
        "body": body,
        "model": model_name,
        "usedFallback": used_fallback,
    }
