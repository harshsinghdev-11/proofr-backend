"""Rule-based multi-section CV fact and metadata extractor."""

from dataclasses import dataclass, field
import re

EDUCATION_WORDS = (
    "education",
    "academic",
    "qualification",
    "university",
    "college",
    "school",
    "degree",
    "coursework",
)
EXPERIENCE_WORDS = (
    "experience",
    "employment",
    "work history",
    "work",
    "internship",
    "professional",
    "career",
    "positions",
)
SKILL_WORDS = (
    "skill",
    "technical",
    "technologies",
    "tools",
    "stack",
    "competenc",
    "proficienc",
    "frameworks",
    "expertise",
)
INTEREST_WORDS = ("interest", "hobby", "hobbies", "passion", "focus area")
SUMMARY_WORDS = ("summary", "objective", "about me", "about", "profile", "overview", "bio")
PROJECT_WORDS = ("project",)
CERT_WORDS = ("certification", "certificate", "license", "credential", "training", "course")
ACHIEVEMENT_WORDS = ("achievement", "award", "honor", "honour", "hackathon", "recognition")
PUBLICATION_WORDS = ("publication", "paper", "research")
LANGUAGE_WORDS = ("language",)
VOLUNTEER_WORDS = ("volunteer", "leadership", "extracurricular", "community", "activities")
IGNORE_WORDS = ("reference", "declaration", "contact")

ALL_KNOWN_SECTION_WORDS = (
    EDUCATION_WORDS
    + EXPERIENCE_WORDS
    + SKILL_WORDS
    + INTEREST_WORDS
    + SUMMARY_WORDS
    + PROJECT_WORDS
    + CERT_WORDS
    + ACHIEVEMENT_WORDS
    + PUBLICATION_WORDS
    + LANGUAGE_WORDS
    + VOLUNTEER_WORDS
    + IGNORE_WORDS
)

SPOKEN_LANGUAGES = {
    "english",
    "hindi",
    "spanish",
    "french",
    "german",
    "mandarin",
    "chinese",
    "japanese",
    "korean",
    "arabic",
    "portuguese",
    "russian",
    "italian",
    "tamil",
    "telugu",
    "bengali",
    "marathi",
    "kannada",
    "malayalam",
    "gujarati",
    "punjabi",
    "urdu",
}

KNOWN_TECH_KEYWORDS = [
    ("Python", r"\bpython\b"),
    ("FastAPI", r"\bfastapi\b"),
    ("Django", r"\bdjango\b"),
    ("Flask", r"\bflask\b"),
    ("JavaScript", r"\bjavascript\b"),
    ("TypeScript", r"\btypescript\b"),
    ("React", r"\breact(?:\.js|js)?\b"),
    ("Next.js", r"\bnext(?:\.js|js)\b"),
    ("Node.js", r"\bnode(?:\.js|js)\b"),
    ("Go", r"\bgolang\b|\bgo\b"),
    ("Rust", r"\brust\b"),
    ("Java", r"\bjava\b"),
    ("C++", r"c\+\+"),
    ("SQL", r"\bsql\b"),
    ("PostgreSQL", r"\bpostgres(?:ql)?\b"),
    ("MongoDB", r"\bmongodb\b"),
    ("Redis", r"\bredis\b"),
    ("Docker", r"\bdocker\b"),
    ("Kubernetes", r"\bkubernetes\b|\bk8s\b"),
    ("AWS", r"\baws\b"),
    ("GCP", r"\bgcp\b|\bgoogle cloud\b"),
    ("GraphQL", r"\bgraphql\b"),
    ("PyTorch", r"\bpytorch\b"),
    ("TensorFlow", r"\btensorflow\b"),
    ("Machine Learning", r"\bmachine learning\b"),
    ("Deep Learning", r"\bdeep learning\b"),
    ("NLP", r"\bnlp\b"),
    ("LLM", r"\bllms?\b"),
    ("RAG", r"\brag\b"),
    ("Fintech", r"\bfintech\b"),
    ("Payments", r"\bpayments?\b"),
    ("Developer Tools", r"\bdeveloper tools\b|\bdevtools\b"),
    ("Supply Chain", r"\bsupply chain\b"),
    ("CI/CD", r"\bci/cd\b"),
    ("Tailwind CSS", r"\btailwind(?:\s+css)?\b"),
]

ROLE_TITLE_WORDS = (
    "engineer",
    "developer",
    "intern",
    "manager",
    "lead",
    "architect",
    "designer",
    "analyst",
    "founder",
    "co-founder",
    "cofounder",
    "ceo",
    "cto",
    "coo",
    "consultant",
    "director",
    "scientist",
    "associate",
    "specialist",
    "head of",
    "vp",
    "president",
    "fellow",
)

ACTION_VERB_STARTS = (
    "built",
    "designed",
    "developed",
    "implemented",
    "created",
    "led",
    "managed",
    "improved",
    "reduced",
    "increased",
    "architected",
    "collaborated",
    "engineered",
    "deployed",
    "maintained",
    "optimized",
    "launched",
    "automated",
    "scaled",
    "researched",
    "mentored",
    "coordinated",
    "analyzed",
    "delivered",
    "worked on",
    "responsible for",
)

DATE_RANGE_RE = re.compile(
    r"(?:\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{4}|\b\d{4})"
    r"\s*(?:[-–—to]+)\s*"
    r"(?:present|current|now|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{4}|\b\d{4})",
    re.I,
)


@dataclass
class FactsPacket:
    doc_id: str
    education: list[str] = field(default_factory=list)
    companies: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    interests: list[str] = field(default_factory=list)
    full_name: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""
    links: list[str] = field(default_factory=list)
    summary: str = ""
    roles: list[str] = field(default_factory=list)
    projects: list[str] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)
    achievements: list[str] = field(default_factory=list)
    publications: list[str] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    volunteering: list[str] = field(default_factory=list)
    other_sections: dict[str, list[str]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "education": list(self.education),
            "companies": list(self.companies),
            "skills": list(self.skills),
            "interests": list(self.interests),
            "fullName": self.full_name,
            "email": self.email,
            "phone": self.phone,
            "location": self.location,
            "links": list(self.links),
            "summary": self.summary,
            "roles": list(self.roles),
            "projects": list(self.projects),
            "certifications": list(self.certifications),
            "achievements": list(self.achievements),
            "publications": list(self.publications),
            "languages": list(self.languages),
            "volunteering": list(self.volunteering),
            "otherSections": {k: list(v) for k, v in self.other_sections.items()},
        }

    def is_empty(self) -> bool:
        return not (
            self.education
            or self.companies
            or self.skills
            or self.interests
            or self.summary
            or self.projects
            or self.certifications
            or self.achievements
            or self.publications
            or self.volunteering
            or self.other_sections
        )


def _clean_heading_text(raw: str) -> str:
    cleaned = re.sub(r"[*_`]", "", raw).strip()
    cleaned = re.sub(r"^(?:\d+|[IVXLCDM]+)[.)]\s+", "", cleaned).strip()
    return cleaned.rstrip(":").strip()


def _match_heading(line: str) -> str | None:
    """Detect markdown headings, bold/numbered/uppercase headers, and custom section titles."""
    stripped = line.strip()
    if not stripped:
        return None

    md_match = re.match(r"^#{1,6}\s+(.+)$", stripped)
    if md_match:
        return _clean_heading_text(md_match.group(1))

    bold_match = re.match(r"^\*\*([^*]{2,60})\*\*:?$", stripped)
    if bold_match:
        candidate = _clean_heading_text(bold_match.group(1))
        if candidate and not candidate.endswith(".") and len(candidate.split()) <= 5:
            return candidate

    plain = _clean_heading_text(stripped)
    if not plain or len(plain) > 45 or "," in plain or plain.endswith(".") or re.search(r"\d", plain):
        return None

    lowered = plain.lower()
    if any(word in lowered for word in ALL_KNOWN_SECTION_WORDS):
        words = plain.split()
        # Require plain (unmarked) headings to be concise (<= 3 words) and title-like
        if len(words) <= 3 and (plain.isupper() or plain == plain.title() or words[0].lower() in ALL_KNOWN_SECTION_WORDS):
            return plain

    # Standalone ALL-CAPS section title like "PATENTS" or "OPEN SOURCE"
    if plain.isupper() and 1 <= len(plain.split()) <= 4 and re.fullmatch(r"[A-Z &/\-]+", plain):
        return plain.title()

    return None


INLINE_SECTION_RE = re.compile(
    r"^(Education|Academic|Qualifications?|Work\s+Experience|Experience|Employment|Internships?|"
    r"Technical\s+Skills|Core\s+Competencies|Skills|Tech\s+Stack|Interests|Hobbies|"
    r"Summary|Objective|About\s+Me|Profile|Projects?|Certifications?|Awards?|Achievements?|"
    r"Publications?|Languages?|Volunteering|Leadership)"
    r"(?:\s*:\s*(.+)|\s+([A-Z0-9•\-\*].+))$"
)


def _match_inline_section(line: str) -> tuple[str, str] | None:
    """Handle PDF lines where pymupdf4llm joins a section title with its first item."""
    stripped = re.sub(r"^\*\*|\*\*$", "", line.strip())
    match = INLINE_SECTION_RE.match(stripped)
    if not match:
        return None
    title = _clean_heading_text(match.group(1))
    remainder = (match.group(2) or match.group(3) or "").strip()
    return (title, remainder) if remainder else None


def _looks_like_subentry_heading(heading: str, raw_line: str, current_title: str) -> bool:
    """Prevent job/project/degree subheadings (e.g. 'Backend Engineer at Razorpay (2022)') from splitting sections."""
    lowered = heading.lower()
    if any(word in lowered for word in ALL_KNOWN_SECTION_WORDS):
        return False
    # Date ranges, 'at Company', separators, or >3 words inside Experience/Education/Projects are entries
    if DATE_RANGE_RE.search(heading) or re.search(r"\b(19|20)\d{2}\b", heading):
        return True
    if re.search(r"\bat\s+[A-Z]", heading) or re.search(r"\s[-–—|]\s", heading):
        return True
    if current_title.lower() != "intro" and (
        raw_line.lstrip().startswith(("###", "**")) or len(heading.split()) > 3
    ):
        return True
    return False


def split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split CV markdown text into (section_title, body) pairs."""
    raw_lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    title = "intro"
    body_lines: list[str] = []

    idx = 0
    while idx < len(raw_lines):
        line = raw_lines[idx]
        # Underlined headings: Title\n=== or Title\n---
        if (
            idx + 1 < len(raw_lines)
            and line.strip()
            and len(line.strip()) <= 50
            and re.fullmatch(r"[=\-]{3,}", raw_lines[idx + 1].strip())
        ):
            sections.append((title, "\n".join(body_lines).strip()))
            title = _clean_heading_text(line)
            body_lines = []
            idx += 2
            continue

        heading = _match_heading(line)
        if heading:
            is_opening_name = (
                title == "intro"
                and not "".join(body_lines).strip()
                and not any(w in heading.lower() for w in ALL_KNOWN_SECTION_WORDS)
                and 1 <= len(heading.split()) <= 4
            )
            if is_opening_name:
                body_lines.append(heading)
            elif _looks_like_subentry_heading(heading, line, title):
                body_lines.append(heading)
            else:
                sections.append((title, "\n".join(body_lines).strip()))
                title = heading
                body_lines = []
            idx += 1
            continue

        inline = _match_inline_section(line)
        if inline:
            in_skills_section = any(w in title.lower() for w in SKILL_WORDS)
            if in_skills_section and any(w in inline[0].lower() for w in SKILL_WORDS + LANGUAGE_WORDS):
                body_lines.append(line)
            else:
                sections.append((title, "\n".join(body_lines).strip()))
                title, remainder = inline
                body_lines = [remainder]
            idx += 1
            continue

        body_lines.append(line)
        idx += 1

    sections.append((title, "\n".join(body_lines).strip()))
    return [(t, b) for t, b in sections if t or b]


def _collect_lines(body: str) -> list[str]:
    lines: list[str] = []
    for raw_line in body.splitlines():
        cleaned = re.sub(r"^[\s\-\*•▪◦▸●]+", "", raw_line.strip())
        cleaned = re.sub(r"[*_`]", "", cleaned).strip()
        if len(cleaned) >= 2:
            lines.append(cleaned)
    return lines


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        val = item.strip()
        if not val:
            continue
        key = val.lower()
        if key in seen:
            continue
        seen.add(key)
        output.append(val)
    return output


def _strip_date_and_location(text: str) -> str:
    cleaned = DATE_RANGE_RE.sub("", text)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" |,-–—\t")
    return cleaned


def _looks_like_role(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(rf"\b{re.escape(w)}\b", lowered) for w in ROLE_TITLE_WORDS)


def _split_skill_tokens(text: str) -> list[str]:
    """Extract clean skill/interest tokens, stripping category prefixes, durations, and prose."""
    tokens: list[str] = []
    for raw_line in text.splitlines():
        line = re.sub(r"^[\s\-\*•|]+", "", raw_line.strip())
        line = re.sub(r"[#*`]", "", line).strip()
        if not line:
            continue
        # Remove markdown table separator rows like |---|---|
        if re.fullmatch(r"[:\-\s|]+", line):
            continue

        # Handle pipes separating multiple categorized groups or table cells
        segments = [seg.strip() for seg in line.split("|") if seg.strip()]
        for seg in segments:
            # Strip category prefix like "Languages: Python, Go" or "Backend - FastAPI, Redis"
            colon_match = re.match(r"^[A-Za-z &/+]{2,30}:\s*(.+)$", seg)
            if colon_match:
                seg = colon_match.group(1).strip()

            for part in re.split(r"[,;/•]+", seg):
                token = part.strip(" -–—•")
                # Strip parenthetical qualifiers like "Python (4 years)"
                token = re.sub(r"\([^)]{1,30}\)", "", token).strip(" -–—")
                if not (1 < len(token) <= 45):
                    continue
                if len(token.split()) > 5:
                    continue
                if token.endswith(".") and not re.search(r"\.[A-Za-z]+$", token):
                    continue
                tokens.append(token)
    return tokens


def _extract_experience_entities(body: str) -> tuple[list[str], list[str]]:
    """Extract (companies, roles) from experience lines, skipping achievement bullet prose."""
    companies: list[str] = []
    roles: list[str] = []

    for raw_line in body.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        is_bullet = bool(re.match(r"^[\-\*•▪◦▸●]\s+", stripped))
        clean = re.sub(r"^[\s\-\*•▪◦▸●]+", "", stripped)
        clean = re.sub(r"[*_`]", "", clean).strip()
        if len(clean) < 2:
            continue

        # Explicit "Role at Company" works even inside bullets or merged lines
        at_match = re.match(
            r"^(.{2,55}?)\s+\bat\s+([A-Za-z0-9][A-Za-z0-9 &.]*(?:-[A-Za-z0-9]+)*)"
            r"(?=\s+[-–—|•]|\s*[|,(]|$)",
            clean,
            re.I,
        )
        if at_match:
            role_part = _strip_date_and_location(at_match.group(1))
            comp_part = _strip_date_and_location(at_match.group(2))
            if comp_part:
                companies.append(comp_part)
            if role_part and not any(role_part.lower().startswith(v) for v in ACTION_VERB_STARTS):
                roles.append(role_part)
            continue

        lowered = clean.lower()
        if is_bullet and any(lowered.startswith(v) for v in ACTION_VERB_STARTS):
            continue
        if is_bullet and len(clean.split()) > 9:
            continue

        no_dates = _strip_date_and_location(clean)
        if not no_dates:
            continue

        sep_match = re.match(r"^(.{2,60}?)\s+(?:[-–—|@·])\s+(.{2,60})$", no_dates)
        if sep_match:
            left = _strip_date_and_location(sep_match.group(1))
            right = _strip_date_and_location(sep_match.group(2))
            left_is_role = _looks_like_role(left)
            right_is_role = _looks_like_role(right)
            if left_is_role and not right_is_role:
                roles.append(left)
                companies.append(right)
            elif right_is_role and not left_is_role:
                companies.append(left)
                roles.append(right)
            else:
                companies.append(right)
                roles.append(left)
            continue

        if _looks_like_role(no_dates) and len(no_dates.split()) <= 6:
            roles.append(no_dates)
        elif not is_bullet and len(no_dates) <= 70 and len(no_dates.split()) <= 6:
            companies.append(no_dates)

    return companies, roles


def _clean_education_lines(lines: list[str]) -> list[str]:
    out: list[str] = []
    for line in lines:
        if re.match(r"^(?:cgpa|gpa|grade|percentage|score)\s*[:\-]", line, re.I):
            continue
        cleaned = _strip_date_and_location(line)
        if cleaned and len(cleaned) >= 3:
            out.append(cleaned)
    return out


def _mine_tech_keywords(text: str) -> list[str]:
    found: list[str] = []
    for label, pattern in KNOWN_TECH_KEYWORDS:
        if re.search(pattern, text, flags=re.I):
            found.append(label)
    return found


def _extract_contact_fields(intro_body: str, full_text: str, initial_links: list[str]) -> tuple[str, str, str, str, list[str]]:
    email_match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", full_text)
    email = email_match.group(0) if email_match else ""

    phone = ""
    contact_slice = intro_body or full_text[:400]
    for m in re.finditer(
        r"(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{2,5}\)?[\s.-]){1,2}\d{4,6}",
        contact_slice,
    ):
        cand = m.group(0).strip()
        digits = re.sub(r"\D", "", cand)
        if 9 <= len(digits) <= 15 and not DATE_RANGE_RE.search(cand):
            phone = cand
            break

    links = list(initial_links)
    for url in re.findall(r"https?://[^\s<>()\[\]]+", full_text):
        links.append(url.rstrip(".,);"))
    links = _dedupe_keep_order(links)

    full_name = ""
    location = ""
    for line in _collect_lines(intro_body):
        segments = [seg.strip() for seg in re.split(r"\s*[|•]\s*", line) if seg.strip()]
        for seg in segments:
            if "@" in seg or "http" in seg.lower() or re.search(r"\d{4,}", seg):
                continue
            if any(word in seg.lower() for word in ALL_KNOWN_SECTION_WORDS):
                continue
            words = seg.split()
            if not full_name and 1 <= len(words) <= 4 and all(w[0].isalpha() for w in words):
                full_name = seg
                continue
            if not location and "," in seg and len(words) <= 5:
                location = seg

    return full_name, email, phone, location, links


def extract_facts_from_markdown(
    doc_id: str,
    text: str,
    *,
    links: list[str] | None = None,
) -> FactsPacket:
    """Extract all resume sections and contact metadata from normalized markdown."""
    sections = split_markdown_sections(text)

    education: list[str] = []
    companies: list[str] = []
    roles: list[str] = []
    skills: list[str] = []
    interests: list[str] = []
    summary_parts: list[str] = []
    projects: list[str] = []
    certifications: list[str] = []
    achievements: list[str] = []
    publications: list[str] = []
    languages: list[str] = []
    volunteering: list[str] = []
    other_sections: dict[str, list[str]] = {}
    warnings: list[str] = []

    intro_body = ""
    mineable_text_parts: list[str] = []

    for title, body in sections:
        if not body.strip():
            continue
        lowered = title.lower()
        lines = _collect_lines(body)

        if lowered == "intro":
            intro_body = body
            continue
        if any(word in lowered for word in IGNORE_WORDS):
            continue
        if any(word in lowered for word in EDUCATION_WORDS):
            education.extend(_clean_education_lines(lines))
        elif any(word in lowered for word in EXPERIENCE_WORDS):
            exp_companies, exp_roles = _extract_experience_entities(body)
            companies.extend(exp_companies)
            roles.extend(exp_roles)
            mineable_text_parts.append(body)
        elif any(word in lowered for word in SKILL_WORDS):
            skills.extend(_split_skill_tokens(body))
        elif any(word in lowered for word in INTEREST_WORDS):
            interests.extend(_split_skill_tokens(body))
        elif any(word in lowered for word in SUMMARY_WORDS):
            summary_parts.append(" ".join(lines))
            mineable_text_parts.append(body)
        elif any(word in lowered for word in PROJECT_WORDS):
            projects.extend(lines)
            mineable_text_parts.append(body)
        elif any(word in lowered for word in CERT_WORDS):
            certifications.extend(lines)
        elif any(word in lowered for word in ACHIEVEMENT_WORDS):
            achievements.extend(lines)
        elif any(word in lowered for word in PUBLICATION_WORDS):
            publications.extend(lines)
        elif any(word in lowered for word in LANGUAGE_WORDS):
            tokens = _split_skill_tokens(body)
            spoken = [t for t in tokens if t.lower() in SPOKEN_LANGUAGES]
            tech = [t for t in tokens if t.lower() not in SPOKEN_LANGUAGES]
            languages.extend(spoken)
            skills.extend(tech)
        elif any(word in lowered for word in VOLUNTEER_WORDS):
            volunteering.extend(lines)
        else:
            section_key = title.title() if title.isupper() else title
            existing = other_sections.get(section_key, [])
            other_sections[section_key] = _dedupe_keep_order([*existing, *lines])

    if mineable_text_parts:
        mined = _mine_tech_keywords("\n".join(mineable_text_parts))
        existing_lower = {s.lower() for s in skills}
        for tech in mined:
            if tech.lower() not in existing_lower:
                skills.append(tech)
                existing_lower.add(tech.lower())

    if not education and not companies and not skills and not interests and text.strip():
        warnings.append("no_section_facts_found_using_light_scan")
        skills.extend(_mine_tech_keywords(text) or _split_skill_tokens(text))
        exp_companies, exp_roles = _extract_experience_entities(text)
        companies.extend(exp_companies)
        roles.extend(exp_roles)

    if not education:
        warnings.append("education_section_empty")
    if not companies:
        warnings.append("companies_section_empty")
    if not skills:
        warnings.append("skills_section_empty")

    full_name, email, phone, location, merged_links = _extract_contact_fields(
        intro_body, text, links or []
    )

    return FactsPacket(
        doc_id=doc_id,
        education=_dedupe_keep_order(education),
        companies=_dedupe_keep_order(companies),
        skills=_dedupe_keep_order(skills),
        interests=_dedupe_keep_order(interests),
        full_name=full_name,
        email=email,
        phone=phone,
        location=location,
        links=merged_links,
        summary=" ".join(summary_parts).strip(),
        roles=_dedupe_keep_order(roles),
        projects=_dedupe_keep_order(projects),
        certifications=_dedupe_keep_order(certifications),
        achievements=_dedupe_keep_order(achievements),
        publications=_dedupe_keep_order(publications),
        languages=_dedupe_keep_order(languages),
        volunteering=_dedupe_keep_order(volunteering),
        other_sections=other_sections,
        warnings=warnings,
    )
