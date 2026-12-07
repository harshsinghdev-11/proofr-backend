"""MongoDB storage for user profiles and candidate founders."""

from datetime import datetime, timezone
import re
import threading
from typing import Any

from pymongo import MongoClient
from pymongo.database import Database

from proofr.config import (
    DEFAULT_EMBED_MODEL,
    get_mongo_db_name,
    get_mongo_uri,
    get_vector_search_candidates,
    get_vector_search_index,
    get_vector_search_limit,
)
from proofr.matcher import FounderFacts, FounderProfile, MatchPreferences, UserProfile

_client_lock = threading.Lock()
_mongo_client: MongoClient | None = None
_indexes_ready = False


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_client() -> MongoClient:
    """Return a cached MongoClient using MONGO_URI."""
    global _mongo_client
    uri = get_mongo_uri()
    if not uri:
        raise ValueError("MONGO_URI environment variable is not set.")

    with _client_lock:
        if _mongo_client is None:
            _mongo_client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        return _mongo_client


def get_database() -> Database:
    return get_client()[get_mongo_db_name()]


def _ensure_user_indexes(db: Database) -> None:
    global _indexes_ready
    if _indexes_ready:
        return
    db["userProfiles"].create_index("profileId", unique=True)
    _indexes_ready = True


def upsert_user_profile(
    *,
    profile_id: str,
    source: str,
    file_name: str,
    facts: dict[str, Any],
    warnings: list[str],
    embedding_vector: list[float],
    model_name: str = DEFAULT_EMBED_MODEL,
    full_name: str = "",
) -> None:
    """Insert or update a user profile in MongoDB userProfiles collection."""
    db = get_database()
    _ensure_user_indexes(db)
    now = utc_now_iso()

    persisted_facts: dict[str, Any] = {
        "education": list(facts.get("education") or []),
        "companies": list(facts.get("companies") or []),
        "skills": list(facts.get("skills") or []),
        "interests": list(facts.get("interests") or []),
        "fullName": str(facts.get("fullName") or full_name or ""),
        "email": str(facts.get("email") or ""),
        "phone": str(facts.get("phone") or ""),
        "location": str(facts.get("location") or ""),
        "links": list(facts.get("links") or []),
        "summary": str(facts.get("summary") or ""),
        "roles": list(facts.get("roles") or []),
        "projects": list(facts.get("projects") or []),
        "certifications": list(facts.get("certifications") or []),
        "achievements": list(facts.get("achievements") or []),
        "publications": list(facts.get("publications") or []),
        "languages": list(facts.get("languages") or []),
        "volunteering": list(facts.get("volunteering") or []),
        "otherSections": dict(facts.get("otherSections") or {}),
    }

    doc: dict[str, Any] = {
        "profileId": profile_id,
        "source": source,
        "fullName": full_name or persisted_facts["fullName"],
        "facts": persisted_facts,
        "warnings": list(warnings),
        "updatedAt": now,
    }
    if file_name:
        doc["fileName"] = file_name
    if embedding_vector:
        doc["embedding"] = {
            "modelName": model_name or DEFAULT_EMBED_MODEL,
            "dimensions": len(embedding_vector),
            "vector": embedding_vector,
        }

    db["userProfiles"].update_one(
        {"profileId": profile_id},
        {"$set": doc, "$setOnInsert": {"createdAt": now}},
        upsert=True,
    )


def get_user_profile_doc(profile_id: str) -> dict[str, Any] | None:
    """Return raw userProfiles document for a profileId, or None."""
    return get_database()["userProfiles"].find_one({"profileId": profile_id})


def get_founder_by_id(founder_id: str) -> FounderProfile | None:
    """Load a single founder by founderId from MongoDB."""
    doc = get_database()["founders"].find_one({"founderId": founder_id})
    if not doc:
        return None
    return founder_profile_from_doc(doc)


def load_user_profile(profile_id: str) -> UserProfile:
    """Load a user profile by profileId from MongoDB."""
    doc = get_database()["userProfiles"].find_one({"profileId": profile_id})
    if not doc:
        raise FileNotFoundError(f"User profile not found: {profile_id}")

    facts = doc.get("facts") or {}
    embedding = doc.get("embedding") or {}
    vector = embedding.get("vector") or []
    return UserProfile(
        doc_id=str(doc.get("profileId", "")),
        education=list(facts.get("education") or []),
        companies=list(facts.get("companies") or []),
        skills=list(facts.get("skills") or []),
        interests=list(facts.get("interests") or []),
        embedding_vector=[float(v) for v in vector],
    )


def founder_profile_from_doc(doc: dict[str, Any]) -> FounderProfile:
    """Map a MongoDB founder document to a FounderProfile dataclass."""
    facts_doc = doc.get("facts") or {}
    embedding_doc = doc.get("embedding") or {}
    vector = embedding_doc.get("vector") or []
    email_doc = doc.get("email") or {}

    return FounderProfile(
        founder_id=str(doc.get("founderId", "")),
        full_name=str(doc.get("fullName", "")),
        company_name=str(doc.get("companyName", "")),
        domain=str(doc.get("domain", "")),
        sector=str(doc.get("sector", "")),
        role=str(doc.get("role", "")),
        source_url=str(doc.get("sourceUrl", "")),
        facts=FounderFacts(
            education=list(facts_doc.get("education") or []),
            companies=list(facts_doc.get("companies") or []),
            skills=list(facts_doc.get("skills") or []),
            interests=list(facts_doc.get("interests") or []),
        ),
        embedding_vector=[float(v) for v in vector],
        email=str(email_doc.get("address", "")),
        email_label=str(email_doc.get("label", "")),
    )


def _build_mongo_filter(preferences: MatchPreferences) -> dict[str, Any]:
    query: dict[str, Any] = {}
    sectors = [s.strip() for s in preferences.sectors if s and s.strip()]
    if sectors:
        query["sector"] = {
            "$in": [re.compile(f"^{re.escape(s)}$", re.I) for s in sectors]
        }
    excluded = [fid.strip() for fid in preferences.exclude_founder_ids if fid and fid.strip()]
    if excluded:
        query["founderId"] = {"$nin": excluded}
    return query


def _filter_by_preferences(
    profiles: list[FounderProfile],
    preferences: MatchPreferences,
) -> list[FounderProfile]:
    sectors = {s.strip().lower() for s in preferences.sectors if s and s.strip()}
    company_names = [c.strip().lower() for c in preferences.company_names if c and c.strip()]
    excluded = {fid.strip() for fid in preferences.exclude_founder_ids if fid and fid.strip()}

    kept: list[FounderProfile] = []
    for profile in profiles:
        if profile.founder_id in excluded:
            continue
        if sectors and profile.sector.lower() not in sectors:
            continue
        if company_names:
            cname = profile.company_name.lower()
            if not any(part in cname for part in company_names):
                continue
        kept.append(profile)
    return kept


def _vector_search_founders(
    db: Database,
    user_vector: list[float],
    preferences: MatchPreferences,
) -> tuple[list[FounderProfile], str]:
    pipeline: list[dict[str, Any]] = [
        {
            "$vectorSearch": {
                "index": get_vector_search_index(),
                "path": "embedding.vector",
                "queryVector": user_vector,
                "numCandidates": get_vector_search_candidates(),
                "limit": get_vector_search_limit(),
            }
        }
    ]
    mongo_filter = _build_mongo_filter(preferences)
    if mongo_filter:
        pipeline.append({"$match": mongo_filter})

    try:
        docs = list(db["founders"].aggregate(pipeline))
        return [founder_profile_from_doc(doc) for doc in docs], ""
    except Exception:
        return [], "vector_search_unavailable"


def list_founders_for_match(
    preferences: MatchPreferences,
    user_vector: list[float],
) -> tuple[list[FounderProfile], int, list[str]]:
    """Fetch candidate founders from MongoDB using $vectorSearch with find() fallback."""
    db = get_database()
    total_count = db["founders"].count_documents({})
    if total_count == 0:
        return [], 0, ["warehouse_empty"]

    warnings: list[str] = []
    if preferences.use_embedding and user_vector:
        profiles, warn = _vector_search_founders(db, user_vector, preferences)
        if warn:
            warnings.append(warn)
        if profiles:
            return _filter_by_preferences(profiles, preferences), total_count, warnings

    docs = list(db["founders"].find(_build_mongo_filter(preferences)))
    profiles = [founder_profile_from_doc(doc) for doc in docs]
    return _filter_by_preferences(profiles, preferences), total_count, warnings
