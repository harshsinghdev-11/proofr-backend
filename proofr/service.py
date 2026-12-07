"""End-to-end CV upload -> extract -> embed -> MongoDB -> founder match service."""

from pathlib import Path
from typing import Any

from proofr.config import DEFAULT_EMBED_MODEL, DEFAULT_TOP_K, MATCH_VERSION, MAX_TOP_K
from proofr.email_drafter import draft_personalized_email
from proofr.embedder import embed_text
from proofr.fact_extractor import FactsPacket, extract_facts_from_markdown
from proofr.matcher import MatchPreferences, UserProfile, rank_founders, score_fact_overlap
from proofr.mongo_store import (
    get_founder_by_id,
    get_user_profile_doc,
    list_founders_for_match,
    upsert_user_profile,
)
from proofr.pdf_parser import parse_pdf_to_markdown


def build_text_from_facts(facts: FactsPacket) -> str:
    """Fallback text representation if extracted PDF text is sparse."""
    parts: list[str] = []
    if facts.full_name:
        parts.append(f"Name: {facts.full_name}")
    if facts.summary:
        parts.append(f"Summary: {facts.summary}")
    if facts.roles:
        parts.append("Roles: " + "; ".join(facts.roles))
    if facts.education:
        parts.append("Education: " + "; ".join(facts.education))
    if facts.companies:
        parts.append("Experience: " + "; ".join(facts.companies))
    if facts.skills:
        parts.append("Skills: " + ", ".join(facts.skills))
    if facts.projects:
        parts.append("Projects: " + "; ".join(facts.projects))
    if facts.certifications:
        parts.append("Certifications: " + "; ".join(facts.certifications))
    if facts.achievements:
        parts.append("Achievements: " + "; ".join(facts.achievements))
    if facts.interests:
        parts.append("Interests: " + ", ".join(facts.interests))
    return "\n".join(parts)


def parse_csv_list(raw: str | list[str] | None) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    return [item.strip() for item in raw.split(",") if item.strip()]


def match_cv_pdf(
    pdf_path: str | Path,
    *,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = 0.0,
    use_embedding: bool = True,
    sectors: str | list[str] | None = None,
    company_names: str | list[str] | None = None,
    exclude_founder_ids: str | list[str] | None = None,
) -> dict[str, Any]:
    """Parse CV PDF, save profile + embedding in MongoDB, and return ranked founders."""
    clamped_top_k = max(1, min(int(top_k), MAX_TOP_K))
    min_score_val = max(0.0, min(float(min_score), 1.0))

    parsed = parse_pdf_to_markdown(pdf_path)
    facts = extract_facts_from_markdown(parsed.doc_id, parsed.text, links=parsed.links)
    warnings = list(parsed.warnings) + list(facts.warnings)

    if facts.is_empty():
        warnings.append("user_facts_empty")

    embed_input = parsed.text or build_text_from_facts(facts)
    vector: list[float] = []
    model_name = DEFAULT_EMBED_MODEL
    if use_embedding and embed_input:
        vector, model_name = embed_text(embed_input)
    elif use_embedding:
        warnings.append("user_embedding_missing")

    facts_dict = facts.to_dict()
    upsert_user_profile(
        profile_id=parsed.doc_id,
        source="cv",
        file_name=parsed.file_name,
        facts=facts_dict,
        warnings=sorted(set(warnings)),
        embedding_vector=vector,
        model_name=model_name,
        full_name=facts.full_name,
    )

    prefs = MatchPreferences(
        top_k=clamped_top_k,
        min_score=min_score_val,
        use_embedding=use_embedding,
        sectors=parse_csv_list(sectors),
        company_names=parse_csv_list(company_names),
        exclude_founder_ids=parse_csv_list(exclude_founder_ids),
    )

    user_profile = UserProfile(
        doc_id=parsed.doc_id,
        education=facts.education,
        companies=facts.companies,
        skills=facts.skills,
        interests=facts.interests,
        embedding_vector=vector,
    )

    candidates, total_count, repo_warnings = list_founders_for_match(prefs, vector)
    warnings.extend(repo_warnings)
    if total_count > 0 and not candidates:
        warnings.append("no_founders_after_preferences")

    ranked, score_warnings = rank_founders(user_profile, candidates, prefs)
    warnings.extend(score_warnings)

    founders_payload = [
        {
            "rank": idx,
            "founderId": row.founder_id,
            "fullName": row.full_name,
            "role": row.role,
            "companyName": row.company_name,
            "domain": row.domain,
            "sector": row.sector,
            "sourceUrl": row.source_url,
            "email": row.email,
            "emailLabel": row.email_label,
            "scores": {
                "final": row.final_score,
                "fact": row.fact_score,
                "embed": row.embed_score,
            },
            "overlapCounts": row.overlap_counts,
            "evidence": row.evidence,
        }
        for idx, row in enumerate(ranked, start=1)
    ]

    return {
        "profileId": parsed.doc_id,
        "fileName": parsed.file_name,
        "source": "cv",
        "matchVersion": MATCH_VERSION,
        "warnings": sorted(set(warnings)),
        "appliedPreferences": {
            "topK": prefs.top_k,
            "minScore": prefs.min_score,
            "useEmbedding": prefs.use_embedding,
            "sectors": prefs.sectors,
            "companyNames": prefs.company_names,
            "excludeFounderIds": prefs.exclude_founder_ids,
        },
        "factsUsed": facts_dict,
        "founders": founders_payload,
        "meta": {
            "totalCandidates": total_count,
            "returned": len(founders_payload),
            "filteredOutByPreferences": max(0, total_count - len(candidates)),
        },
    }


def format_markdown_summary(result: dict[str, Any]) -> str:
    """Format a match response dictionary as a readable Markdown table."""
    if result.get("error"):
        return f"### Error\n\n`{result['error']}`"

    founders = result.get("founders") or []
    facts = result.get("factsUsed") or {}
    warnings = result.get("warnings") or []

    lines = [
        f"### Profile `{result.get('profileId', '')}` ({result.get('fileName', '')})",
        f"- **Skills extracted:** {', '.join(facts.get('skills') or []) or 'None'}",
        f"- **Companies extracted:** {', '.join(facts.get('companies') or []) or 'None'}",
        f"- **Education extracted:** {', '.join(facts.get('education') or []) or 'None'}",
        f"- **Interests extracted:** {', '.join(facts.get('interests') or []) or 'None'}",
    ]
    if warnings:
        lines.append(f"- **Warnings:** {', '.join(warnings)}")

    if not founders:
        lines.append("\nNo matching founders found.")
        return "\n".join(lines)

    lines.extend(
        [
            "",
            "| Rank | Founder | Company | Sector | Final | Fact | Embed | Evidence |",
            "|---:|---|---|---|---:|---:|---:|---|",
        ]
    )
    for row in founders:
        scores = row.get("scores") or {}
        evidence = "; ".join(row.get("evidence") or []) or "-"
        lines.append(
            f"| {row.get('rank')} "
            f"| {row.get('fullName', '')} "
            f"| {row.get('companyName', '')} "
            f"| {row.get('sector', '')} "
            f"| {scores.get('final', 0):.4f} "
            f"| {scores.get('fact', 0):.4f} "
            f"| {scores.get('embed', 0):.4f} "
            f"| {evidence} |"
        )
    return "\n".join(lines)


def handle_match_cv(
    pdf_file: str | None,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = 0.0,
    use_embedding: bool = True,
    sectors: str = "",
    company_names: str = "",
) -> tuple[dict[str, Any], str]:
    """Gradio-friendly handler returning (json_payload, markdown_summary)."""
    if not pdf_file:
        err = {"error": "Please upload a PDF CV file.", "founders": []}
        return err, format_markdown_summary(err)

    try:
        result = match_cv_pdf(
            pdf_file,
            top_k=int(top_k),
            min_score=float(min_score),
            use_embedding=bool(use_embedding),
            sectors=sectors,
            company_names=company_names,
        )
        return result, format_markdown_summary(result)
    except Exception as exc:
        err = {"error": str(exc), "founders": []}
        return err, format_markdown_summary(err)


def draft_founder_email(
    *,
    profile_id: str,
    founder_id: str,
    tone: str = "concise",
    custom_note: str = "",
    sender_name: str = "",
) -> dict[str, Any]:
    """Load user profile + founder from MongoDB and draft a personalized email."""
    pid = profile_id.strip()
    fid = founder_id.strip()
    if not pid:
        raise ValueError("profile_id is required.")
    if not fid:
        raise ValueError("founder_id is required.")

    user_doc = get_user_profile_doc(pid)
    if not user_doc:
        raise FileNotFoundError(f"User profile not found: {pid}")

    founder = get_founder_by_id(fid)
    if not founder:
        raise FileNotFoundError(f"Founder not found: {fid}")

    facts_doc = user_doc.get("facts") or {}
    user_facts: dict[str, Any] = {
        "education": list(facts_doc.get("education") or []),
        "companies": list(facts_doc.get("companies") or []),
        "skills": list(facts_doc.get("skills") or []),
        "interests": list(facts_doc.get("interests") or []),
        "roles": list(facts_doc.get("roles") or []),
        "projects": list(facts_doc.get("projects") or []),
        "achievements": list(facts_doc.get("achievements") or []),
        "summary": str(facts_doc.get("summary") or ""),
    }
    user_profile = UserProfile(
        doc_id=pid,
        education=user_facts["education"],
        companies=user_facts["companies"],
        skills=user_facts["skills"],
        interests=user_facts["interests"],
    )
    _, _, details = score_fact_overlap(user_profile, founder.facts)
    evidence = [f"Shared {ftype}: {val}" for ftype, val in details]

    resolved_name = (
        sender_name.strip()
        or str(user_doc.get("fullName") or "").strip()
        or str(facts_doc.get("fullName") or "").strip()
    )
    draft = draft_personalized_email(
        user_name=resolved_name,
        user_facts=user_facts,
        founder=founder,
        evidence=evidence,
        tone=tone,
        custom_note=custom_note,
    )

    return {
        "profileId": pid,
        "founderId": founder.founder_id,
        "founderName": founder.full_name,
        "founderRole": founder.role,
        "companyName": founder.company_name,
        "toEmail": founder.email,
        "emailLabel": founder.email_label,
        "subject": draft["subject"],
        "body": draft["body"],
        "evidenceUsed": evidence,
        "model": draft["model"],
        "usedFallback": draft["usedFallback"],
    }


def format_email_markdown(result: dict[str, Any]) -> str:
    if result.get("error"):
        return f"### Error\n\n`{result['error']}`"
    to_email = result.get("toEmail") or "(no email on record)"
    return (
        f"### Draft for {result.get('founderName', '')} ({result.get('companyName', '')})\n"
        f"- **To:** `{to_email}` ({result.get('emailLabel') or 'unlabeled'})\n"
        f"- **Subject:** {result.get('subject', '')}\n"
        f"- **Model:** `{result.get('model', '')}`"
        f"{' (template fallback)' if result.get('usedFallback') else ''}\n\n"
        f"---\n\n{result.get('body', '')}"
    )


def handle_draft_email(
    profile_id: str,
    founder_id: str,
    tone: str = "concise",
    custom_note: str = "",
    sender_name: str = "",
) -> tuple[dict[str, Any], str]:
    """Gradio-friendly handler returning (draft_json, markdown_preview)."""
    try:
        result = draft_founder_email(
            profile_id=profile_id,
            founder_id=founder_id,
            tone=tone,
            custom_note=custom_note,
            sender_name=sender_name,
        )
        return result, format_email_markdown(result)
    except Exception as exc:
        err = {"error": str(exc)}
        return err, format_email_markdown(err)
