"""Fact overlap + semantic embedding scoring and ranking for founder matching."""

from dataclasses import dataclass, field
from functools import lru_cache
import json
from pathlib import Path
import re

from proofr.config import (
    DEFAULT_TOP_K,
    EMBED_WEIGHT,
    FACT_SCORE_CAP_DIVISOR,
    FACT_TYPE_WEIGHTS,
    FACT_WEIGHT,
)

ALIASES_PATH = Path(__file__).resolve().parent / "aliases.json"


@dataclass
class UserProfile:
    doc_id: str
    education: list[str] = field(default_factory=list)
    companies: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    interests: list[str] = field(default_factory=list)
    embedding_vector: list[float] = field(default_factory=list)


@dataclass
class FounderFacts:
    education: list[str] = field(default_factory=list)
    companies: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    interests: list[str] = field(default_factory=list)


@dataclass
class FounderProfile:
    founder_id: str
    full_name: str
    company_name: str
    domain: str
    sector: str
    facts: FounderFacts
    embedding_vector: list[float] = field(default_factory=list)
    role: str = ""
    source_url: str = ""
    email: str = ""
    email_label: str = ""


@dataclass
class MatchPreferences:
    top_k: int = DEFAULT_TOP_K
    min_score: float = 0.0
    use_embedding: bool = True
    sectors: list[str] = field(default_factory=list)
    company_names: list[str] = field(default_factory=list)
    exclude_founder_ids: list[str] = field(default_factory=list)


@dataclass
class RankedFounder:
    founder_id: str
    full_name: str
    company_name: str
    domain: str
    sector: str
    role: str
    source_url: str
    final_score: float
    fact_score: float
    embed_score: float
    evidence: list[str] = field(default_factory=list)
    overlap_counts: dict[str, int] = field(default_factory=dict)
    email: str = ""
    email_label: str = ""


@lru_cache(maxsize=1)
def load_alias_groups() -> dict[str, dict[str, list[str]]]:
    if not ALIASES_PATH.is_file():
        return {}
    return json.loads(ALIASES_PATH.read_text(encoding="utf-8"))


def normalize_phrase(text: str) -> str:
    cleaned = text.lower().strip()
    cleaned = re.sub(r"[*_`#]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def canonical_token(token: str, group_name: str) -> str:
    norm = normalize_phrase(token)
    if len(norm) < 2:
        return ""
    groups = load_alias_groups().get(group_name, {})
    for canonical, aliases in groups.items():
        if norm == canonical or norm in aliases:
            return canonical
    return norm


def _extract_skill_tokens(raw_lines: list[str]) -> set[str]:
    tokens: set[str] = set()
    for line in raw_lines:
        for part in re.split(r"[,|\n:/&]+", line):
            phrase = normalize_phrase(part)
            if not phrase:
                continue
            canon = canonical_token(phrase, "skills")
            if canon and len(canon) >= 2:
                tokens.add(canon)
            for word in re.findall(r"[a-z0-9.+#]+", phrase):
                if len(word) < 2:
                    continue
                word_canon = canonical_token(word, "skills")
                if word_canon:
                    tokens.add(word_canon)
    return tokens


def _extract_phrase_items(raw_lines: list[str], group_name: str) -> set[str]:
    items: set[str] = set()
    groups = load_alias_groups().get(group_name, {})
    for line in raw_lines:
        phrase = normalize_phrase(line)
        if len(phrase) < 3:
            continue
        canon = canonical_token(phrase, group_name)
        if canon:
            items.add(canon)
        items.add(phrase)
        for canonical, aliases in groups.items():
            if any(re.search(rf"\b{re.escape(variant)}\b", phrase) for variant in (canonical, *aliases)):
                items.add(canonical)
    return items


def _user_fact_sets(user: UserProfile) -> dict[str, set[str]]:
    return {
        "skill": _extract_skill_tokens(user.skills),
        "education": _extract_phrase_items(user.education, "schools"),
        "company": _extract_phrase_items(user.companies, "companies"),
        "interest": _extract_phrase_items(user.interests, "skills"),
    }


def _founder_fact_sets(facts: FounderFacts) -> dict[str, set[str]]:
    return {
        "skill": {canonical_token(item, "skills") for item in facts.skills if item} - {""},
        "education": {canonical_token(item, "schools") for item in facts.education if item} - {""},
        "company": {canonical_token(item, "companies") for item in facts.companies if item} - {""},
        "interest": {canonical_token(item, "skills") for item in facts.interests if item} - {""},
    }


def _phrases_overlap(user_items: set[str], founder_value: str, group_name: str) -> bool:
    founder_norm = canonical_token(founder_value, group_name)
    if not founder_norm:
        return False
    if founder_norm in user_items:
        return True
    return any(
        founder_norm in user_item or user_item in founder_norm
        for user_item in user_items
    )


def score_fact_overlap(
    user: UserProfile,
    founder_facts: FounderFacts,
) -> tuple[float, dict[str, int], list[tuple[str, str]]]:
    """Compute weighted normalized fact overlap score and overlap details."""
    user_sets = _user_fact_sets(user)
    founder_sets = _founder_fact_sets(founder_facts)
    counts = {"skill": 0, "education": 0, "company": 0, "interest": 0}
    details: list[tuple[str, str]] = []

    for fact_type in ("skill", "education", "company", "interest"):
        group = (
            "schools"
            if fact_type == "education"
            else "companies"
            if fact_type == "company"
            else "skills"
        )
        if fact_type in ("skill", "interest"):
            shared = sorted(user_sets[fact_type] & founder_sets[fact_type])
            for token in shared:
                counts[fact_type] += 1
                details.append((fact_type, token))
        else:
            for founder_val in sorted(founder_sets[fact_type]):
                if _phrases_overlap(user_sets[fact_type], founder_val, group):
                    counts[fact_type] += 1
                    details.append((fact_type, founder_val))

    if sum(len(values) for values in user_sets.values()) == 0:
        return 0.0, counts, details

    raw = sum(FACT_TYPE_WEIGHTS[ftype] * cnt for ftype, cnt in counts.items())
    normalized = min(1.0, raw / FACT_SCORE_CAP_DIVISOR)
    return round(normalized, 4), counts, details


def score_embedding_similarity(
    user_vector: list[float],
    founder_vector: list[float],
) -> float:
    """Compute non-negative cosine similarity between two vectors."""
    if not user_vector or not founder_vector or len(user_vector) != len(founder_vector):
        return 0.0
    dot = sum(a * b for a, b in zip(user_vector, founder_vector))
    left_norm = sum(a * a for a in user_vector) ** 0.5
    right_norm = sum(b * b for b in founder_vector) ** 0.5
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    cosine = dot / (left_norm * right_norm)
    return round(max(0.0, cosine), 4)


def rank_founders(
    user: UserProfile,
    candidates: list[FounderProfile],
    preferences: MatchPreferences,
) -> tuple[list[RankedFounder], list[str]]:
    """Score, sort, and filter candidate founders."""
    warnings: list[str] = []
    rows: list[RankedFounder] = []

    for profile in candidates:
        fact_score, counts, details = score_fact_overlap(user, profile.facts)
        embed_score = 0.0
        if preferences.use_embedding:
            if profile.embedding_vector and user.embedding_vector:
                embed_score = score_embedding_similarity(
                    user.embedding_vector, profile.embedding_vector
                )
            elif not profile.embedding_vector:
                warnings.append(f"founder_missing_embedding:{profile.founder_id}")

        if preferences.use_embedding and user.embedding_vector:
            final_score = round(
                FACT_WEIGHT * fact_score + EMBED_WEIGHT * embed_score, 4
            )
        else:
            final_score = round(FACT_WEIGHT * fact_score, 4)

        evidence = [
            f"Shared {ftype}: {val} (founder: {profile.founder_id})"
            for ftype, val in details
        ]
        rows.append(
            RankedFounder(
                founder_id=profile.founder_id,
                full_name=profile.full_name,
                company_name=profile.company_name,
                domain=profile.domain,
                sector=profile.sector,
                role=profile.role,
                source_url=profile.source_url,
                final_score=final_score,
                fact_score=fact_score,
                embed_score=embed_score,
                evidence=evidence,
                overlap_counts=counts,
                email=profile.email,
                email_label=profile.email_label,
            )
        )

    rows.sort(
        key=lambda row: (
            -row.final_score,
            -row.fact_score,
            -row.overlap_counts.get("skill", 0),
            row.founder_id,
        )
    )
    filtered = [row for row in rows if row.final_score >= preferences.min_score]
    return filtered[: preferences.top_k], warnings
