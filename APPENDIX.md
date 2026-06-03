# APPENDIX

## A. CODING

### APP.PY
```python
import streamlit as st

from modules.claim_decomposition import decompose_claims
from modules.claim_scoring import score_claims
from modules.claim_verification import verify_claims
from modules.correction_module import correct_claims
from modules.evidence_retrieval import retrieve_evidence
from modules.output_module import display_results
from modules.query_generation import generate_queries


def analyze_summary(summary_text):
    claims = decompose_claims(summary_text)
    analysis_results = []

    for claim in claims:
        search_query = generate_queries(claim)
        evidence_items = retrieve_evidence(claim, search_query)
        verification_result = verify_claims(claim, evidence_items)
        verification_status = verification_result["status"]
        confidence_score = score_claims(
            verification_status,
            verification_result.get("similarity_score", 0.0),
            verification_result.get("best_relevance_score", 0),
        )
        correction_result = correct_claims(claim, verification_status, evidence_items)

        analysis_results.append(
            {
                "claim": claim,
                "query": search_query,
                "evidence": evidence_items,
                "verification": verification_status,
                "verification_reason": verification_result["reason"],
                "score": confidence_score,
                "corrected": correction_result["correction"],
                "output": correction_result["output"],
            }
        )

    return analysis_results

st.set_page_config(page_title="MedVerify", layout="wide")

st.title("Factual Hallucination Detection in Medical Summaries")
st.markdown("---")

summary = st.text_area(
    "Enter Medical Summary:",
    height=200,
    placeholder="e.g., Diabetes is cured by insulin...",
)

if st.button("Analyze Summary"):
    if summary:
        with st.spinner("Processing..."):
            results = analyze_summary(summary)
            display_results(summary, results)
    else:
        st.warning("Please enter a summary first.")
```

### CLAIM_DECOMPOSITION.PY
```python
import re


def _basic_sentence_split(text):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    cleaned_parts = []

    for part in parts:
        cleaned = part.strip().strip('"').strip("'")
        if cleaned:
            cleaned_parts.append(cleaned)

    return cleaned_parts


def decompose_claims(text):
    """Break a summary into smaller claim-like sentences."""
    try:
        import spacy

        nlp = spacy.load("en_core_sci_sm")
    except Exception:
        return _basic_sentence_split(text)

    doc = nlp(text)
    claims = []
    for sentence in doc.sents:
        cleaned = sentence.text.strip().strip('"').strip("'")
        if cleaned:
            claims.append(cleaned)

    return claims
```

### CLAIM_VERIFICATION.PY
```python
import numpy as np

def cosine_similarity(vec1, vec2):
    dot = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot / (norm1 * norm2) if norm1 > 0 and norm2 > 0 else 0.0

_embeddings_model = None

def get_embeddings_model():
    global _embeddings_model
    if _embeddings_model is None:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            # Load a PubMedBERT model via LangChain
            _embeddings_model = HuggingFaceEmbeddings(model_name="pritamdeka/S-PubMedBert-MS-MARCO")
        except Exception as e:
            print(f"Error loading PubMedBERT via LangChain: {e}")
            _embeddings_model = "fallback"
    return _embeddings_model

def _normalize_words(text):
    cleaned_text = (
        text.lower()
        .replace(",", " ")
        .replace(".", " ")
        .replace("(", " ")
        .replace(")", " ")
        .replace(":", " ")
    )
    return {word for word in cleaned_text.split() if word}

def verify_claims(claim, evidence_list):
    """Estimate whether the retrieved evidence supports a claim using LangChain and PubMedBERT semantic similarity."""
    if not evidence_list:
        return {
            "status": "Uncertain",
            "reason": "No relevant PubMed evidence was found for this claim.",
            "similarity_score": 0.0,
            "best_relevance_score": 0,
        }

    evidence_text = " ".join(
        f"{item['title']} {item.get('abstract', '')}" for item in evidence_list
    )
    
    best_relevance = max((item.get("relevance_score", 0) for item in evidence_list), default=0)

    model = get_embeddings_model()
    if model and model != "fallback":
        try:
            claim_embedding = model.embed_query(claim)
            evidence_embedding = model.embed_query(evidence_text)
            similarity = cosine_similarity(claim_embedding, evidence_embedding)
        except Exception as e:
            print(f"Embedding error: {e}")
            similarity = 0.0
    else:
        # Fallback to simple overlap calculation if LangChain/PubMedBERT is not yet installed
        claim_keywords = _normalize_words(claim)
        evidence_keywords = _normalize_words(evidence_text)
        overlap = len(claim_keywords.intersection(evidence_keywords))
        similarity = min(overlap * 0.1, 1.0) 

    similarity = round(float(similarity), 4)

    # Use semantic similarity thresholds instead of raw keyword match count
    if similarity >= 0.65 or best_relevance >= 6:
        return {
            "status": "Supported",
            "reason": (
                f"The claim has strong semantic overlap with the retrieved PubMed evidence "
                f"(similarity score {similarity:.2f}, best keyword relevance {best_relevance})."
            ),
            "similarity_score": similarity,
            "best_relevance_score": best_relevance,
        }
    if similarity >= 0.40 or best_relevance >= 3:
        return {
            "status": "Uncertain",
            "reason": (
                f"Only partial semantic overlap was found with PubMed evidence "
                f"(similarity score {similarity:.2f}, best keyword relevance {best_relevance})."
            ),
            "similarity_score": similarity,
            "best_relevance_score": best_relevance,
        }

    return {
        "status": "Not Supported",
        "reason": (
            f"The retrieved PubMed evidence is not semantically closely related to the claim "
            f"(similarity score {similarity:.2f}, best keyword relevance: {best_relevance})."
        ),
        "similarity_score": similarity,
        "best_relevance_score": best_relevance,
    }
```

### EVIDENCE_RETRIEVAL.PY
```python
import xml.etree.ElementTree as ET
import requests

PUBMED_SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_SUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
PUBMED_FETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
PUBMED_ARTICLE_URL = "https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
REQUEST_TIMEOUT = 15
CLAIM_STOP_WORDS = {
    "is", "are", "by", "the", "a", "an", "in", "on", "for", "with",
    "used", "to", "commonly", "can", "be", "and", "of", "this", "that",
    "these", "those",
}


def _normalize_text(text):
    return (
        text.lower()
        .replace(",", " ")
        .replace(".", " ")
        .replace("(", " ")
        .replace(")", " ")
        .replace(":", " ")
        .replace(";", " ")
    )


def _extract_claim_keywords(claim):
    words = _normalize_text(claim).split()
    return {word for word in words if word.isalnum() and word not in CLAIM_STOP_WORDS}


def _parse_abstracts(xml_text):
    """Read PubMed abstract text from the efetch XML response."""
    abstracts_by_pmid = {}

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return abstracts_by_pmid

    for article in root.findall(".//PubmedArticle"):
        pmid = article.findtext(".//PMID", default="").strip()
        abstract_nodes = article.findall(".//Abstract/AbstractText")

        abstract_parts = []
        for node in abstract_nodes:
            label = node.attrib.get("Label", "").strip()
            text = "".join(node.itertext()).strip()
            if not text:
                continue
            abstract_parts.append(f"{label}: {text}" if label else text)

        abstracts_by_pmid[pmid] = " ".join(abstract_parts)

    return abstracts_by_pmid


def _build_evidence_item(pmid, summary_data, abstracts_by_pmid):
    article = summary_data.get(pmid, {})
    authors = article.get("authors", [])

    return {
        "pmid": pmid,
        "title": article.get("title", "No title"),
        "abstract": abstracts_by_pmid.get(pmid, "") or "Abstract not available from PubMed.",
        "source": article.get("source", "Unknown"),
        "pubdate": article.get("pubdate", "Unknown"),
        "authors": [author.get("name", "") for author in authors if author.get("name")],
        "url": PUBMED_ARTICLE_URL.format(pmid=pmid),
    }


def _score_evidence_relevance(claim_keywords, evidence_item):
    title_words = set(_normalize_text(evidence_item["title"]).split())
    abstract_words = set(_normalize_text(evidence_item["abstract"]).split())

    title_overlap = len(claim_keywords.intersection(title_words))
    abstract_overlap = len(claim_keywords.intersection(abstract_words))
    relevance_score = (title_overlap * 2) + abstract_overlap

    return {
        "title_overlap": title_overlap,
        "abstract_overlap": abstract_overlap,
        "relevance_score": relevance_score,
    }


def _filter_relevant_evidence(claim, evidence_items, max_results):
    claim_keywords = _extract_claim_keywords(claim)
    if not claim_keywords:
        return evidence_items[:max_results]

    ranked_items = []
    for evidence_item in evidence_items:
        relevance = _score_evidence_relevance(claim_keywords, evidence_item)
        if relevance["title_overlap"] == 0 and relevance["abstract_overlap"] < 2:
            continue

        enriched_item = evidence_item.copy()
        enriched_item.update(relevance)
        ranked_items.append(enriched_item)

    ranked_items.sort(
        key=lambda item: (
            item["relevance_score"],
            item["title_overlap"],
            item["abstract_overlap"],
        ),
        reverse=True,
    )
    return ranked_items[:max_results]


def retrieve_evidence(claim, query, max_results=5):
    """Fetch PubMed evidence and keep only items that are relevant to the claim."""
    try:
        search_params = {
            "db": "pubmed",
            "term": query,
            "retmode": "json",
            "sort": "relevance",
            "retmax": max_results,
        }
        search_response = requests.get(PUBMED_SEARCH_URL, params=search_params, timeout=REQUEST_TIMEOUT)
        search_response.raise_for_status()
        ids = search_response.json().get("esearchresult", {}).get("idlist", [])

        if not ids:
            return []

        id_string = ",".join(ids)

        summary_params = {
            "db": "pubmed",
            "id": id_string,
            "retmode": "json",
        }
        summary_response = requests.get(PUBMED_SUMMARY_URL, params=summary_params, timeout=REQUEST_TIMEOUT)
        summary_response.raise_for_status()
        summary_data = summary_response.json().get("result", {})

        fetch_params = {
            "db": "pubmed",
            "id": id_string,
            "retmode": "xml",
            "rettype": "abstract",
        }
        fetch_response = requests.get(PUBMED_FETCH_URL, params=fetch_params, timeout=REQUEST_TIMEOUT)
        fetch_response.raise_for_status()
        abstracts_by_pmid = _parse_abstracts(fetch_response.text)

        raw_evidence = [_build_evidence_item(pmid, summary_data, abstracts_by_pmid) for pmid in ids]
        return _filter_relevant_evidence(claim, raw_evidence, max_results)
    except Exception as e:
        print(f"Error retrieving evidence from PubMed: {e}")
        return []
```

### CLAIM_SCORING.PY
```python
STATUS_BASE_SCORES = {
    "Supported": 0.75,
    "Uncertain": 0.45,
    "Not Supported": 0.20,
}


def score_claims(status, similarity_score=0.0, best_relevance_score=0):
    """Assign a confidence score using status plus semantic similarity and relevance."""
    base_score = STATUS_BASE_SCORES.get(status, 0.0)
    
    # Scale similarity score (0.0 to 1.0) into a bonus. Max bonus ~0.15
    similarity_bonus = min(similarity_score * 0.15, 0.15)
    relevance_bonus = min(best_relevance_score * 0.02, 0.10)

    if status == "Not Supported":
        return round(min(base_score + min(similarity_bonus, 0.03), 0.30), 2)

    return round(min(base_score + similarity_bonus + relevance_bonus, 0.95), 2)
```

### CORRECTION_MODULE.PY
```python
def correct_claims(claim, status, evidence):
    """Return a correction note and the text that should appear in the output."""
    if status == "Supported":
        return {
            "correction": "No correction needed. This claim is supported by the retrieved PubMed evidence.",
            "output": claim,
        }

    if not evidence:
        return {
            "correction": "Automatic correction was skipped because no reliable PubMed evidence was found.",
            "output": claim,
        }

    if status == "Uncertain":
        return {
            "correction": "Automatic correction was skipped because the evidence is only partially relevant. Manual review is recommended.",
            "output": claim,
        }

    best_evidence = evidence[0]["title"]
    best_pmid = evidence[0]["pmid"]
    revised_output = f"{claim} [Needs revision based on PubMed evidence: PMID {best_pmid}]"
    return {
        "correction": (
            f"The claim may be incorrect. Based on PubMed evidence "
            f"({best_evidence}, PMID: {best_pmid}), this statement should be revised."
        ),
        "output": revised_output,
    }
```

### QUERY_GENERATION.PY
```python
STOP_WORDS = {
    "is", "are", "by", "the", "a", "an", "in", "on", "for", "with",
    "used", "to", "commonly", "can", "be", "and", "of",
}


def generate_queries(claim):
    """Turn a claim into a compact PubMed-friendly search query."""
    words = claim.lower().replace(",", " ").replace(".", " ").split()
    keywords = [word for word in words if word not in STOP_WORDS and word.isalnum()]
    return " ".join(keywords)
```

### OUTPUT_MODULE.PY
```python
import streamlit as st


def _render_evidence_item(evidence):
    st.markdown(
        f"- [{evidence['title']}]({evidence['url']})  \n"
        f"  **PMID:** {evidence['pmid']} | **Source:** {evidence['source']} | **Published:** {evidence['pubdate']}"
    )

    if evidence["authors"]:
        st.caption("Authors: " + ", ".join(evidence["authors"][:5]))

    abstract_preview = evidence["abstract"][:500]
    if len(evidence["abstract"]) > 500:
        abstract_preview += "..."
    st.caption(abstract_preview)


def display_results(original, results):
    """Render the summary analysis in Streamlit."""
    st.subheader("Original Summary")
    st.info(original)

    st.subheader("Detailed Analysis")
    for index, result in enumerate(results, start=1):
        with st.expander(f"Claim {index}: {result['claim']}"):
            st.write(f"**Claim:** {result['claim']}")
            st.write(f"**Query:** {result['query']}")
            st.write("**Evidence:**")

            if not result["evidence"]:
                st.write("No PubMed evidence found for this claim.")
            else:
                for evidence in result["evidence"]:
                    _render_evidence_item(evidence)

            st.write(f"**Verification:** {result['verification']}")
            st.write(f"**Reason:** {result['verification_reason']}")
            st.write(f"**Scoring:** {result['score']}")
            st.write(f"**Correction:** {result['corrected']}")
            st.write(f"**Output:** {result['output']}")

    st.subheader("Final Corrected Summary")
    final_text = " ".join(result["output"] for result in results)
    st.success(final_text)
```
