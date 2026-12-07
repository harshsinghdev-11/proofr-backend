"""Rule-based CV fact extraction from markdown sections."""

from dataclasses import dataclass, field
import re

EDUCATION_WORDS = (
    "education",
    "academic",
    "qualification",
    "university",
    "college",
    "school",
)
EXPERIENCE_WORDS = (
    "experience",
    "employment",
    "work",
    "internship",
    "professional",
    "career",
)
SKILL_WORDS = ("skill", "technical", "technologies", "tools", "stack")
INTEREST_WORDS = ("interest", "hobby", "hobbies", "activities", "passion")
ALL_SECTION_WORDS = EDUCATION_WORDS + EXPERIENCE_WORDS + SKILL_WORDS + INTEREST_WORDS


@dataclass
class FactsPacket:
    doc_id: str
    education: list[str] = field(default_factory=list)
    companies: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    interests: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "education": list(self.education),
            "companies": list(self.companies),
            "skills": list(self.skills),
            "interests": list(self.interests),
        }

    def is_empty(self) -> bool:
        return not (self.education or self.companies or self.skills or self.interests)


def _match_heading(line: str) -> str | None:
    """Detect markdown headings (# Heading) or standalone bold/uppercase section titles."""
    stripped = line.strip()
    if not stripped:
        return None

    md_match = re.match(r"^#{1,6}\s+(.+)$", stripped)
    if md_match:
        return md_match.group(1).strip()

    bold_match = re.match(r"^\*\*([^*]{2,60})\*\*:?$", stripped)
    if bold_match:
        candidate = bold_match.group(1).strip()
        if any(word in candidate.lower() for word in ALL_SECTION_WORDS):
            return candidate

    plain = stripped.rstrip(":")
    if len(plain) <= 45 and plain.replace(" ", "").isalpha():
        lowered = plain.lower()
        if any(word in lowered for word in ALL_SECTION_WORDS):
            return plain

    return None


INLINE_SECTION_RE = re.compile(
    r"^(Education|Academic|Qualifications?|Work\s+Experience|Experience|Employment|Internships?|"
    r"Technical\s+Skills|Skills|Tech\s+Stack|Interests|Hobbies)"
    r"(?:\s*:\s*(.+)|\s+([A-Z0-9•\-\*].+))$"
)


def _match_inline_section(line: str) -> tuple[str, str] | None:
    """Handle PDF lines where pymupdf4llm joins a section title with its first item."""
    stripped = re.sub(r"^\*\*|\*\*$", "", line.strip())
    match = INLINE_SECTION_RE.match(stripped)
    if not match:
        return None
    title = match.group(1).strip()
    remainder = (match.group(2) or match.group(3) or "").strip()
    return (title, remainder) if remainder else None


def split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split CV markdown text into (section_title, body) pairs."""
    sections: list[tuple[str, str]] = []
    title = "intro"
    body_lines: list[str] = []

    for line in text.splitlines():
        heading = _match_heading(line)
        if heading:
            sections.append((title, "\n".join(body_lines).strip()))
            title = heading
            body_lines = []
            continue

        inline = _match_inline_section(line)
        if inline:
            sections.append((title, "\n".join(body_lines).strip()))
            title, remainder = inline
            body_lines = [remainder]
        else:
            body_lines.append(line)

    sections.append((title, "\n".join(body_lines).strip()))
    return [(t, b) for t, b in sections if t or b]


def _collect_lines(body: str) -> list[str]:
    lines: list[str] = []
    for raw_line in body.splitlines():
        cleaned = re.sub(r"^[\s\-\*•]+", "", raw_line.strip())
        cleaned = re.sub(r"[*_`]", "", cleaned).strip()
        if len(cleaned) >= 2:
            lines.append(cleaned)
    return lines


def _split_skill_tokens(text: str) -> list[str]:
    plain = re.sub(r"[#*`]", " ", text)
    parts = re.split(r"[,\n|;/]+", plain)
    tokens: list[str] = []
    for part in parts:
        token = part.strip(" -•")
        if 1 < len(token) <= 80:
            tokens.append(token)
    return tokens


def _pick_company_names(lines: list[str]) -> list[str]:
    companies: list[str] = []
    for line in lines:
        at_match = re.search(r"\bat\s+([A-Za-z0-9][A-Za-z0-9 &.\-]{1,60})", line, re.I)
        if at_match:
            companies.append(at_match.group(1).strip())
            continue
        role_match = re.match(r"^([A-Za-z][^,\n]{0,40})\s+[-–—]\s+(.+)$", line)
        if role_match:
            companies.append(role_match.group(2).strip())
            continue
        if len(line) <= 120:
            companies.append(line)
    return companies


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        output.append(item)
    return output


def extract_facts_from_markdown(doc_id: str, text: str) -> FactsPacket:
    """Extract education, companies, skills, and interests from normalized markdown."""
    sections = split_markdown_sections(text)
    education: list[str] = []
    companies: list[str] = []
    skills: list[str] = []
    interests: list[str] = []
    warnings: list[str] = []

    for title, body in sections:
        lowered = title.lower()
        lines = _collect_lines(body)
        if any(word in lowered for word in EDUCATION_WORDS):
            education.extend(lines)
        elif any(word in lowered for word in EXPERIENCE_WORDS):
            companies.extend(_pick_company_names(lines))
        elif any(word in lowered for word in SKILL_WORDS):
            skills.extend(_split_skill_tokens(body))
        elif any(word in lowered for word in INTEREST_WORDS):
            interests.extend(_split_skill_tokens(body))

    if not education and not companies and not skills and not interests and text.strip():
        warnings.append("no_section_facts_found_using_light_scan")
        skills.extend(_split_skill_tokens(text))
        companies.extend(_pick_company_names(_collect_lines(text)))

    if not education:
        warnings.append("education_section_empty")
    if not companies:
        warnings.append("companies_section_empty")
    if not skills:
        warnings.append("skills_section_empty")

    return FactsPacket(
        doc_id=doc_id,
        education=_dedupe_keep_order(education),
        companies=_dedupe_keep_order(companies),
        skills=_dedupe_keep_order(skills),
        interests=_dedupe_keep_order(interests),
        warnings=warnings,
    )
