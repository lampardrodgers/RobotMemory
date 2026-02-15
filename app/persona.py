from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

from app.store import SQLiteStore


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        normalized = value.strip()
        if not normalized:
            continue
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(normalized)
    return out


def render_persona_prompt(profile: dict[str, Any]) -> str:
    traits = ", ".join(profile.get("core_traits", [])) or "neutral, helpful, consistent"
    style = profile.get("speaking_style", "") or "concise and clear"
    catchphrases = ", ".join(profile.get("catchphrases", [])) or "none"
    taboo = ", ".join(profile.get("taboo", [])) or "none"
    boundaries = ", ".join(profile.get("boundaries", [])) or "follow safety policy first"
    return (
        "Persona Profile\n"
        f"- Traits: {traits}\n"
        f"- Speaking Style: {style}\n"
        f"- Catchphrases: {catchphrases}\n"
        f"- Taboo: {taboo}\n"
        f"- Boundaries: {boundaries}\n"
        "- Priority Order: safety > user preference > role persona\n"
    )


@dataclass(slots=True)
class PersonaImportResult:
    profile_patch: dict[str, Any]
    source_excerpt: str


class PersonaService:
    def __init__(self, store: SQLiteStore) -> None:
        self._store = store

    def get_profile(self, household_id: str, subject_id: str = "agent") -> dict[str, Any]:
        return self._store.get_persona_profile(household_id, subject_id)

    def update_profile(self, household_id: str, subject_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        profile = self.get_profile(household_id, subject_id)
        profile["household_id"] = household_id
        profile["subject_id"] = subject_id
        for key in ("core_traits", "catchphrases", "taboo", "boundaries"):
            if key in patch and patch[key] is not None:
                current = profile.get(key, [])
                values = patch[key]
                if isinstance(values, str):
                    values = [part.strip() for part in values.split(",")]
                profile[key] = _dedupe(current + list(values))
        if patch.get("speaking_style"):
            profile["speaking_style"] = str(patch["speaking_style"]).strip()
        if patch.get("adaptation_mode"):
            profile["adaptation_mode"] = patch["adaptation_mode"]
        self._store.upsert_persona_profile(profile)
        return profile

    def set_profile(self, household_id: str, subject_id: str, profile: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "household_id": household_id,
            "subject_id": subject_id,
            "core_traits": _dedupe(profile.get("core_traits", [])),
            "speaking_style": profile.get("speaking_style", ""),
            "catchphrases": _dedupe(profile.get("catchphrases", [])),
            "taboo": _dedupe(profile.get("taboo", [])),
            "boundaries": _dedupe(profile.get("boundaries", [])),
            "adaptation_mode": profile.get("adaptation_mode", "light_auto"),
        }
        self._store.upsert_persona_profile(payload)
        return payload

    def import_from_web(self, query_or_url: str) -> PersonaImportResult:
        if query_or_url.startswith("http://") or query_or_url.startswith("https://"):
            content = self._fetch_url_text(query_or_url)
        else:
            content = self._search_web_text(query_or_url)
        patch = self._extract_persona_patch(content)
        excerpt = content[:600].replace("\n", " ").strip()
        return PersonaImportResult(profile_patch=patch, source_excerpt=excerpt)

    def auto_adapt(
        self,
        household_id: str,
        subject_id: str,
        user_message: str,
        assistant_message: str,
    ) -> dict[str, Any]:
        profile = self.get_profile(household_id, subject_id)
        mode = profile.get("adaptation_mode", "light_auto")
        if mode == "manual":
            return {"auto_applied": False, "pending_change_id": None}

        lower_user = user_message.lower()
        minor_patch: dict[str, Any] = {}
        major_patch: dict[str, Any] = {}

        style_hits = []
        style_map = {
            "concise": ["brief", "concise", "short"],
            "warm": ["warm", "gentle", "kind"],
            "playful": ["funny", "playful", "humor"],
            "formal": ["formal", "professional"],
            "calm": ["calm", "steady"],
        }
        for style, keywords in style_map.items():
            if any(keyword in lower_user for keyword in keywords):
                style_hits.append(style)
        if style_hits:
            minor_patch["speaking_style"] = " + ".join(style_hits)

        catchphrase_match = re.search(r"(catchphrase|口头禅)\s*[:：]\s*([^\n\r]+)", user_message, flags=re.I)
        if catchphrase_match:
            minor_patch["catchphrases"] = [catchphrase_match.group(2).strip()]

        major_markers = [
            "from now on you are",
            "you are now",
            "从现在开始你是",
            "以后你是",
            "change your personality",
        ]
        if any(marker in lower_user for marker in major_markers):
            major_patch["core_traits"] = [user_message.strip()[:120]]

        pending_change_id: str | None = None
        auto_applied = False
        if minor_patch:
            self.update_profile(household_id, subject_id, minor_patch)
            auto_applied = True
        if major_patch and mode != "full_auto":
            pending_change_id = self._store.add_pending_persona_change(
                household_id=household_id,
                subject_id=subject_id,
                diff=major_patch,
                reason="major_persona_shift_detected",
            )
        elif major_patch and mode == "full_auto":
            self.update_profile(household_id, subject_id, major_patch)
            auto_applied = True

        return {"auto_applied": auto_applied, "pending_change_id": pending_change_id}

    def _fetch_url_text(self, url: str) -> str:
        request = Request(url, headers={"User-Agent": "memory-agent/0.1"})
        with urlopen(request, timeout=8.0) as response:
            text = response.read().decode("utf-8", errors="ignore")
        return re.sub(r"\s+", " ", text)[:12000]

    def _search_web_text(self, query: str) -> str:
        encoded = quote(query)
        endpoint = f"https://api.duckduckgo.com/?q={encoded}&format=json&no_html=1&skip_disambig=1"
        request = Request(endpoint, headers={"User-Agent": "memory-agent/0.1"})
        with urlopen(request, timeout=8.0) as response:
            data = json.loads(response.read().decode("utf-8", errors="ignore"))
        segments = [data.get("AbstractText", ""), data.get("Heading", ""), data.get("Definition", "")]
        related = data.get("RelatedTopics") or []
        for item in related[:6]:
            if isinstance(item, dict) and item.get("Text"):
                segments.append(item["Text"])
        combined = " ".join(part for part in segments if part)
        if combined.strip():
            return combined[:12000]
        return query

    def _extract_persona_patch(self, text: str) -> dict[str, Any]:
        lowered = text.lower()
        trait_candidates = [
            "calm",
            "kind",
            "curious",
            "playful",
            "serious",
            "logical",
            "confident",
            "gentle",
            "direct",
            "sarcastic",
            "heroic",
            "cold",
            "warm",
        ]
        core_traits = [trait for trait in trait_candidates if trait in lowered][:6]
        quoted = re.findall(r"\"([^\"]{2,80})\"", text)
        catchphrases = _dedupe(quoted[:5])
        speaking_style = ""
        if "formal" in lowered:
            speaking_style = "formal"
        elif "humor" in lowered or "funny" in lowered:
            speaking_style = "playful"
        elif "concise" in lowered:
            speaking_style = "concise"
        elif "gentle" in lowered or "warm" in lowered:
            speaking_style = "warm"

        boundaries: list[str] = []
        if "never" in lowered:
            boundaries.append("respect hard constraints from source profile")

        return {
            "core_traits": core_traits,
            "catchphrases": catchphrases,
            "speaking_style": speaking_style,
            "boundaries": boundaries,
        }
