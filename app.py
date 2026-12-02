import re
from dataclasses import dataclass, field
from typing import List, Literal, Optional

import numpy as np
import requests
import streamlit as st
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FACT_DB = [
    {
        "id": "FC-001",
        "claim": "Drinking boiled neem water cures all types of viral fevers within 24 hours.",
        "verdict": "false",
        "explanation": "No clinical evidence shows neem water cures all viral fevers within 24 hours; medical evaluation is required for persistent fever.",
    },
    {
        "id": "FC-002",
        "claim": "The Reserve Bank of India is the central banking institution of India.",
        "verdict": "true",
        "explanation": "Established under the RBI Act, 1934, the Reserve Bank of India serves as India's central bank and regulates monetary policy.",
    },
    {
        "id": "FC-003",
        "claim": "Eating raw garlic completely prevents COVID-19 infection.",
        "verdict": "false",
        "explanation": "Health agencies note there is no scientific evidence that eating raw garlic prevents COVID-19 infection.",
    },
    {
        "id": "FC-004",
        "claim": "Solar photovoltaic panels convert sunlight directly into electricity.",
        "verdict": "true",
        "explanation": "Photovoltaic cells generate direct current electricity when exposed to light via the photovoltaic effect.",
    },
    {
        "id": "FC-005",
        "claim": "Drinking hot lemon water kills coronavirus in the throat immediately.",
        "verdict": "false",
        "explanation": "Warm liquids can soothe a throat, but drinking lemon water does not eliminate coronavirus infection.",
    },
]

SENSATIONAL_PHRASES = {
    "shocking",
    "shocker",
    "exposed",
    "bombshell",
    "miracle",
    "secret they hide",
    "mainstream media won't tell",
    "100% cured",
    "instant cure",
    "outrage",
    "catastrophe",
    "unbelievable",
    "must see",
    "cover-up",
    "hoax",
    "destroying",
    "panic",
    "alarming",
    "explosive",
    "censored",
    "doctors shocked",
    "overnight",
}


@dataclass
class RedFlag:
    category: str
    detail: str
    severity: Literal["low", "medium", "high"]


@dataclass
class ClaimResult:
    claim: str
    status: Literal["supported", "contradicted", "unverified"]
    similarity: float
    explanation: str


@dataclass
class CredibilityReport:
    credibility_score: int
    verdict: Literal["Likely Credible", "Mixed / Needs Caution", "Likely Misinformation"]
    sensationalism_index: float
    red_flags: List[RedFlag] = field(default_factory=list)
    claims: List[ClaimResult] = field(default_factory=list)
    explanations: List[str] = field(default_factory=list)


def load_article_from_url(url: str) -> str:
    resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    text = " ".join(p for p in paragraphs if len(p) > 35)
    if len(text) < 50:
        raise ValueError("Could not extract enough readable text from the URL.")
    return text


def flag_sensationalism(text: str) -> tuple[float, List[RedFlag]]:
    flags: List[RedFlag] = []
    lower = text.lower()

    matched_phrases = [
        phrase
        for phrase in SENSATIONAL_PHRASES
        if re.search(rf"\b{re.escape(phrase)}\b", lower)
    ]
    if matched_phrases:
        flags.append(
            RedFlag(
                category="Sensationalist Language",
                detail=f"Flagged terms: {', '.join(sorted(matched_phrases))}",
                severity="high" if len(matched_phrases) >= 2 else "medium",
            )
        )

    excl_count = text.count("!")
    if excl_count >= 2:
        flags.append(
            RedFlag(
                category="Excessive Exclamation Marks",
                detail=f"Found {excl_count} exclamation marks ('!').",
                severity="medium",
            )
        )

    alpha_words = re.findall(r"\b[A-Za-z]{3,}\b", text)
    caps_words = [
        w
        for w in alpha_words
        if w.isupper() and w not in {"RBI", "WHO", "AI", "UN", "URL", "API"}
    ]
    caps_ratio = (len(caps_words) / len(alpha_words)) if alpha_words else 0.0
    if caps_ratio > 0.12 and len(caps_words) >= 2:
        flags.append(
            RedFlag(
                category="ALL-CAPS Words",
                detail=f"{len(caps_words)} words in ALL CAPS ({caps_ratio:.0%} of words).",
                severity="medium",
            )
        )

    index = (
        min(len(matched_phrases) * 0.25, 0.65)
        + min(excl_count * 0.07, 0.25)
        + min(caps_ratio * 0.8, 0.25)
    )
    return round(min(index, 1.0), 2), flags


def extract_claims_without_llm(text: str) -> List[str]:
    raw_sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    claims: List[str] = []

    for sent in raw_sentences:
        cleaned = re.sub(r"\s+", " ", sent).strip()
        if len(cleaned) < 20 or cleaned.endswith("?"):
            continue
        cleaned = re.sub(
            r"^(SHOCKING|UNBELIEVABLE|EXPLOSIVE|BREAKING|HOAX|EXPOSED|MIRACLE)[!:\s-]+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        if cleaned and cleaned not in claims:
            claims.append(cleaned)
        if len(claims) >= 6:
            break

    return claims if claims else [text.strip()]


def check_claims_against_fact_db(
    claims: List[str], fact_db: list[dict]
) -> List[ClaimResult]:
    fact_claims = [item["claim"] for item in fact_db]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(fact_claims + claims)
    fact_vecs = matrix[: len(fact_db)]
    claim_vecs = matrix[len(fact_db) :]

    sim_matrix = cosine_similarity(claim_vecs, fact_vecs)
    results: List[ClaimResult] = []

    for i, claim in enumerate(claims):
        best_idx = int(np.argmax(sim_matrix[i]))
        best_sim = float(sim_matrix[i][best_idx])
        matched = fact_db[best_idx]

        if best_sim >= 0.16:
            status: Literal["supported", "contradicted", "unverified"] = (
                "contradicted" if matched["verdict"] == "false" else "supported"
            )
            results.append(
                ClaimResult(
                    claim=claim,
                    status=status,
                    similarity=round(best_sim, 2),
                    explanation=matched["explanation"],
                )
            )
        else:
            results.append(
                ClaimResult(
                    claim=claim,
                    status="unverified",
                    similarity=round(best_sim, 2),
                    explanation="No close match found in the curated fact database.",
                )
            )

    return results


def analyze_credibility(
    text: Optional[str] = None, url: Optional[str] = None
) -> CredibilityReport:
    article_text = (text or "").strip()
    if not article_text and url:
        article_text = load_article_from_url(url.strip())
    if not article_text:
        raise ValueError("Please provide article text or a valid article URL.")

    sens_index, red_flags = flag_sensationalism(article_text)
    claims = extract_claims_without_llm(article_text)
    claim_results = check_claims_against_fact_db(claims, FACT_DB)

    score = 72.0
    explanations: List[str] = []

    contradicted = [c for c in claim_results if c.status == "contradicted"]
    supported = [c for c in claim_results if c.status == "supported"]
    unverified = [c for c in claim_results if c.status == "unverified"]

    if contradicted:
        penalty = min(len(contradicted) * 25.0, 60.0)
        score -= penalty
        explanations.append(
            f"-{int(penalty)} pts: {len(contradicted)} claim(s) contradict curated fact-checks."
        )

    if supported:
        boost = min(len(supported) * 10.0, 20.0)
        score += boost
        explanations.append(
            f"+{int(boost)} pts: {len(supported)} claim(s) align with curated facts."
        )

    if sens_index > 0:
        sens_penalty = round(sens_index * 25.0, 1)
        score -= sens_penalty
        explanations.append(
            f"-{sens_penalty} pts: Sensationalism index is {sens_index:.2f}."
        )

    if unverified and not contradicted:
        explanations.append(
            f"Note: {len(unverified)} claim(s) are unverified against the local fact DB."
        )

    final_score = int(max(0, min(100, round(score))))
    if final_score >= 70:
        verdict: Literal[
            "Likely Credible", "Mixed / Needs Caution", "Likely Misinformation"
        ] = "Likely Credible"
    elif final_score >= 45:
        verdict = "Mixed / Needs Caution"
    else:
        verdict = "Likely Misinformation"

    if not explanations:
        explanations.append("Neutral tone with no contradictory claims detected.")

    return CredibilityReport(
        credibility_score=final_score,
        verdict=verdict,
        sensationalism_index=sens_index,
        red_flags=red_flags,
        claims=claim_results,
        explanations=explanations,
    )


st.set_page_config(page_title="News Credibility Analyzer", layout="wide")
st.title("News Credibility & Misinformation Analyzer")
st.caption("Paste news text or enter a URL to check claims, sensationalism flags, and credibility score.")

mode = st.radio("Input Type", ["Paste Text", "Article URL"], horizontal=True)
article_input = ""
url_input = ""

if mode == "Paste Text":
    article_input = st.text_area("Article Text", height=180, placeholder="Paste news article here...")
else:
    url_input = st.text_input("Article URL", placeholder="https://example.com/news-article")

if st.button("Analyze Article", type="primary"):
    try:
        with st.spinner("Analyzing article..."):
            report = analyze_credibility(
                text=article_input if mode == "Paste Text" else None,
                url=url_input if mode == "Article URL" else None,
            )

        st.subheader(f"Score: {report.credibility_score}/100 — {report.verdict}")
        st.metric("Sensationalism Index", f"{report.sensationalism_index:.2f}")

        st.markdown("### Explanations")
        for exp in report.explanations:
            st.write(f"- {exp}")

        st.markdown("### Red Flags")
        if not report.red_flags:
            st.write("No sensationalist red flags detected.")
        else:
            for rf in report.red_flags:
                st.write(f"- **[{rf.severity.upper()}] {rf.category}:** {rf.detail}")

        st.markdown("### Extracted Claims & Fact DB Check")
        for c in report.claims:
            st.write(f"- **[{c.status.upper()} | similarity={c.similarity}]** {c.claim}")
            st.caption(c.explanation)
    except Exception as exc:
        st.error(f"Error: {exc}")