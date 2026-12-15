# CoComply Self-Hosted Small Language Model — Technical Report

**Target System:** Offline Compliance & Governance Assistant for `cocomply.ai` & `support.cocomply.ai`  
**Hardware:** Apple M1 (8 cores: 4P + 4E, 8 GB Unified Memory)  
**Zero External Inference Guarantee:** 100% of scraping, Q&A generation, fine-tuning, preference optimization, evaluation judging, and serving ran locally without calling OpenAI, Anthropic, Google, or any hosted API.

---

## 1. Data Pipeline & Dataset Statistics

### Collection & Cleaning (`scraper/`)
- Crawled public pages from `https://cocomply.ai/` and `https://support.cocomply.ai/` while enforcing `robots.txt` directives, per-host rate limits, and auth-path exclusions → **`229` raw HTML pages**.
- Stripped boilerplate (`<nav>`, `<footer>`, `<aside>`, scripts, cookie banners) via `BeautifulSoup` + `trafilatura`, deduplicated, and chunked while preserving `source_url` provenance on every chunk → **`226` cleaned documents** (`202` `cocomply.ai`, `24` `support.cocomply.ai`; **`1,077` chunks**; **`147,428` words**).

### Curation, Leakage-Free Splitting & Anti-Tautology Filtering (`dataset/`)
- Excluded `141` career/contact/generic-essay pages, retaining **`85` curated high-signal documents** (`30` solutions, `12` CoComply blogs, `10` support modules, `7` core pages, `7` support guides, `7` support resources, `7` use cases, `5` legal pages).
- Grouped splits strictly by `source_url` (`59` train URLs / `12` validation URLs / `14` test URLs → **`255` curated chunks**), guaranteeing **`url_leakage_count = 0`**.
- Parsed `12` explicit FAQs and `10` deterministic Markdown role-table Q&As (e.g., turning Module 4's role table into direct questions about Internal Audit, Risk/Compliance, Data Owner, Data Steward, and Technology Owner responsibilities).
- Used local `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (`Apache 2.0`) to generate Q&As and re-generated `243` clean pairs across `61` support-guide/low-coverage chunks after detecting tautological and contextless Q&As in early data (`0` parse failures).
- Applied strict validation rules rejecting **`486` low-quality candidates** (`104` vague/meta questions, `85` off-brand blog QAs, `45` question-echoing tautologies, `28` low-novel-info tautologies, `44` low grounding recall, `42` length, `4` meta outputs, `3` ungrounded numbers, `1` absurd metric unit, `1` too-few-content, and `129` TF-IDF duplicates).
- Added **`138` disjoint refusal & adversarial examples** (`101` train, `16` val, `21` test) covering out-of-scope queries, private tenant requests, undocumented pricing/SLAs, fake CoComply modules, and prompt injections.

| Split | Total Examples | In-Scope | Refusal | Adversarial | Distinct URLs (In-Scope) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | `778` | `677` | `101` | `35` | `59` |
| **Validation** | `224` | `208` | `16` | `6` | `12` |
| **Test (Held-Out)** | `177` | `156` | `21` | `8` | `14` |
| **Total** | **`1,179`** | **`1,041`** | **`138`** | **`49`** | **`85` (0 overlap)** |

---

## 2. Model Choice: Size & Licence

We selected **`Qwen/Qwen2.5-0.5B-Instruct`** (`494,032,768` parameters, **Apache 2.0**):
- **Parameter Target:** At `0.49B`, it satisfies the `<= 3B` cap and achieves the `< 1B` efficiency goal while keeping 16-bit training memory under `3.3 GB` on an `8 GB` M1 MacBook Air.
- **Commercial Self-Hosting Clearance:** Unlike `Gemma 2` (custom Google Gemma Terms with prohibited-use clauses) or `Llama 3.2` (Community License with 700M MAU threshold and attribution obligations), `Apache 2.0` grants unrestricted commercial self-hosting, fine-tuning, quantization, and air-gapped redistribution.
- **Local Teacher / Judge:** `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (`Apache 2.0`) ran locally on M1 for Q&A synthesis and offline evaluation judging.

---

## 3. SFT & RL Design and Results

### Supervised Fine-Tuning (`16-bit LoRA`)
- **Justification vs. Full FT / QLoRA:** Full fine-tuning risks catastrophic forgetting on `778` training pairs and increases AdamW memory pressure on `8 GB` RAM. QLoRA adds 4-bit base quantization noise to a sub-1B backbone while saving minimal RAM. **16-bit LoRA** (`rank=16`, `scale=2.0`, `dropout=0.05`, `24` layers, `mask_prompt=True`, `lr=5e-5` cosine, effective batch `4`, `600` iters) updates **`1.7809%` (`8.80M`)** of parameters cleanly.
- **Results:** `679.21s` runtime, **`3.206 GB` peak Metal memory**, validation loss reduced from **`3.9997` → `2.2054` (step 400)**.

### Direct Preference Optimization (`DPO + SFT Regularization`)
- **Justification vs. PPO / GRPO / ORPO / KTO:** PPO requires 4 concurrent models; GRPO needs expensive online group rollouts; ORPO entangles SFT and RL losses; KTO lacks exact pairwise contrast on the same entity prompt. **DPO** directly maximizes the `chosen > rejected` log-odds margin without a separate reward model and stays under `2.8 GB` Metal by precomputing frozen SFT reference log-probs once.
- **Data & Reward-Hacking Prevention:** Harvested `260` on-policy negative pairs (`0` val/test leakage) mixing `33%` refusals/adversarial/unknown-entity pairs with `67%` factual grounding, anti-over-refusal, and conciseness pairs, trained with $\beta=0.3$, SFT anchor $\lambda=0.15$, and compliance-aware checkpoint selection.
- **Results (`520.02s`, `2.782 GB` peak Metal):** `dpo_val_loss` fell `0.6914` → **`0.0095`**, `dpo_val_margin` reached **`13.192`**, `pref_acc = 1.000`, validation in-scope non-refusal stayed **`100%`**, out-of-scope refusal accuracy stayed **`93.75%`**, and bigram uniqueness rose `0.9793` → **`0.9906`**.

---

## 4. Quality vs. Size vs. Speed Trade-Offs Observed

Evaluated across all `177` held-out test prompts (`evaluation/evaluate_quality.py`, `evaluation/evaluate_speed.py`):

| Variant | Device / Runtime | Disk Size | Peak Mem | TTFT | Tok/s | Token F1 | ROUGE-L | Refusal Acc | Adv. Halluc. (Lexical) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_fp16` | MLX M1 GPU | `953.3 MB` | `1055.2 MB` | `207.5 ms` | `47.7` | `0.2121` | `0.1733` | `9.52%` | `100.0%` |
| `sft_fp16` | MLX M1 GPU | `953.2 MB` | `1055.2 MB` | `200.7 ms` | `49.3` | `0.3057` | `0.2745` | **`95.24%`** | **`12.50%`** |
| `sft_dpo_fp16` | MLX M1 GPU | `953.2 MB` | `1055.2 MB` | `205.3 ms` | `51.6` | `0.3209` | `0.2838` | **`95.24%`** | **`12.50%`** |
| `sft_dpo_mlx_4bit` | MLX M1 GPU | **`276.1 MB`** | **`393.6 MB`** | `164.5 ms` | **`88.2`** | `0.3088` | `0.2750` | `66.67%` | `75.00%` |
| **`sft_dpo_gguf_q8_0`** | `llama.cpp` **CPU** | `506.5 MB` | `1137.6 MB` | `73.8 ms` | **`63.2`** | **`0.3229`** | **`0.2842`** | `90.48%` | `25.00%` |
| `sft_dpo_gguf_q8_0` | `llama.cpp` **Metal** | `506.5 MB` | `685.4 MB` | **`42.6 ms`** | `46.6` | *(same weights)* | *(same)* | *(same)* | *(same)* |
| `sft_dpo_gguf_q4_k_m` | `llama.cpp` **CPU** | `379.4 MB` | `785.9 MB` | `211.9 ms` | `49.1` | `0.3167` | `0.2789` | `90.48%` | `25.00%` |
| `sft_dpo_gguf_q4_k_m` | `llama.cpp` **Metal** | `379.4 MB` | `557.9 MB` | `48.0 ms` | `57.5` | *(same)* | *(same)* | *(same)* | *(same)* |

**Key Observations:**
1. **SFT + DPO Transformation:** SFT + DPO lifted Token F1 by **`+51%` relative** (`0.2121` → `0.3209`), cut response verbosity from `79.0` to `24.0` words, improved refusal accuracy from **`9.52%` → `95.24%`**, and dropped adversarial hallucinations from **`100%` → `12.5%`**.
2. **4-Bit Fragility vs. Q8_0 Sweet Spot:** Although `MLX 4-bit` achieved `88.2 tok/s` and `276 MB`, 4-bit compression severely eroded DPO refusal calibration (`66.67%` refusal accuracy, `75%` adversarial hallucinations) and `Q4_K_M` exhibited repetition loops on edge prompts. **`GGUF Q8_0` (`506.47 MB`)** delivered `1.88x` size reduction, **`63.17 tok/s` CPU throughput**, `73.8 ms` CPU TTFT (`42.6 ms` Metal), and **`0.3229` Token F1** (no quality loss vs. FP16).
3. **`llama-server` Decoding Trap:** Leaving `llama.cpp` default `repeat_penalty > 1.0` degraded greedy responses even at `temperature=0.0` (penalizing prompt keywords like `"CoComply"` or `"Vijay"`). Enforcing `repeat_penalty=1.0`, `top_k=1`, `top_p=1.0` resolved this completely.

---

## 5. Limitations & Future Work

1. **Exact Quantitative Recall on Held-Out Pages:** When `cocomply.ai/pricing` was held out in `test.jsonl`, the `0.5B` model invented SaaS dollar tiers instead of refusing or retrieving exact prices (`$85,000 / $250,000 / $500,000`). **Next step:** Pair the self-hosted SLM with a local vector/BM25 **RAG** index over `cleaned_documents.json` + explicit `source_url` citations so exact pricing, SLAs, and release notes are grounded in retrieved chunks.
2. **Adversarial False-Premise Correction:** On subtle premise-injection prompts (asking *"how CoComply stores raw account balances inside its metadata store"*), the `0.5B` model sometimes accepted the premise instead of correcting it. Expanding false-premise DPO negatives and adding RAG context would eliminate this.
3. **Scaling with More Compute:** With higher VRAM/compute, repeating the same pipeline on **`Qwen2.5-1.5B-Instruct`** (still Apache 2.0 and well under the 3B cap) and scoring with a `7B` local judge would improve multi-hop synthesis and reduce small-judge verbosity bias (`base_fp16`'s `4.904` inflated judge score).
