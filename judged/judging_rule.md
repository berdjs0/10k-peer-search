# Judging rule (graded relevance 0–2)

**Unit judged:** a *firm* returned for a free-text query.

**What the judge sees** (`peersearch judge`): the firm's name, its SIC description, the opening of
its latest Item 1 (business overview, system-independent), and the passage that best matches the
query. Firms are shown in random order within each query, and the judge does not see which system
retrieved them (blind pooling).

| label | meaning | test question |
|---|---|---|
| **2** — relevant | the activity in the query is the firm's **core business** (a main segment or the main revenue source). The firm belongs in a competitor list for this query. | "Would an analyst put this firm in a comps table for this query?" → yes |
| **1** — partially relevant | the activity is a **secondary segment**, a **planned or small** business line, or the firm is **directly adjacent**: it supplies or serves this exact market (e.g. a battery-materials miner for "lithium-ion battery cells"). | "Is the firm materially exposed to this business?" → partly |
| **0** — not relevant | different business; the query topic appears only in passing: risk factors, regulation, customers mentioned by name, competition paragraphs, or generic boilerplate. | otherwise |

**Edge cases**
- A firm that only *mentions* the query topic as a customer, competitor or regulation (e.g. a trucking company discussing gig-worker law AB5 for a ride-hailing query) → **0**.
- Shell companies or SPACs that plan to enter the industry → **1** if the plan is specific, otherwise **0**.
- If unsure between two labels, take the lower one.

**Pooling:** for every query, the top-10 firms of every evaluated system (BM25, dense chunks,
dense centroid, RRF hybrid, convex hybrid, final) are merged and judged once. Unjudged firms count
as non-relevant (0).

**Binary metrics:** MAP, MRR and P@10 treat label ≥ 1 as relevant. nDCG@10 uses the graded labels
with gain 2^label − 1.
