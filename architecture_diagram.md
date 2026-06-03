# System Architecture Diagram

```mermaid
graph TD
    A[User Input: Medical Summary] -->|Streamlit UI| B(Claim Decomposition)
    B -->|SciSpacy| C(Query Generation)
    C -->|Keywords| D(Evidence Retrieval)
    D -->|PubMed API| E(Verification & Scoring)
    E -->|LangChain & PubMedBERT| F{Is Claim True?}
    F -->|Verified| G[Final Output: Verified Summary]
    F -->|Refuted| H[Correction Module]
    H -->|Corrects False Info| G
```
