# Task 5: Auto-Tagging Support Tickets Using a Local LLM

Intern: Junaid

Internship: DevelopersHub Corporation — AI/ML Engineering Internship

---

## Objective

Automatically assign the top 3 most relevant category tags to free-text customer support tickets using prompt engineering with a local LLM. Three prompting strategies are implemented and compared — zero-shot, few-shot, and chain-of-thought — to measure how each affects classification accuracy. No labeled training data, no model fine-tuning, no API key required.

---

## Dataset

- **Source:** Synthetic dataset generated directly inside the notebook — no download needed
- **Records:** 30 support tickets across 10 balanced categories (3 tickets per category)
- **Format:** Free-text customer messages, each with a ground truth label for evaluation
- **Saved as:** `support_tickets.csv` (auto-generated when Cell 3 runs)

| Category | Sample Ticket |
|---|---|
| Billing | "I was charged twice for my subscription this month." |
| Technical Issue | "The app keeps crashing every time I open the settings menu." |
| Account Access | "My account has been locked after 3 failed login attempts." |
| Password Reset | "The password reset link I received has already expired." |
| Refund Request | "I purchased the premium plan by mistake and want a full refund." |
| Shipping & Delivery | "My order was supposed to arrive 5 days ago but is still in transit." |
| Product Defect | "The screen on my laptop developed a bright line after two weeks." |
| Feature Request | "It would be great if you could add a dark mode to the app." |
| Installation Help | "The installer gives an error and stops at 45 percent on Windows 11." |
| General Inquiry | "What are the differences between your basic and premium plans?" |

---

## Tag System

10 predefined categories provided to the LLM in every prompt:

| Tag | Description |
|---|---|
| Billing | Invoice errors, unexpected charges, subscription payment issues |
| Technical Issue | Bugs, crashes, errors, slow performance, broken features |
| Account Access | Cannot log in, account locked, suspended, or blocked |
| Password Reset | Forgot password, reset email not received, expired reset link |
| Refund Request | Requesting money back for a purchase or service |
| Shipping & Delivery | Late delivery, wrong item received, tracking issues |
| Product Defect | Physical damage, broken product, manufacturing flaw |
| Feature Request | Suggestions for new features or product improvements |
| Installation Help | Cannot install software, setup errors, compatibility issues |
| General Inquiry | Questions about pricing, plans, policies, or hours |

---

## Data Preprocessing

- No traditional cleaning was needed — the dataset is synthetically generated with clean, well-formed text and no missing values.
- Each ticket was kept as raw free text with no stemming, stopword removal, or tokenization. The LLM processes natural language directly.
- A JSON output parser with a text-scan fallback was written to handle edge cases where the model adds extra text around its JSON response or uses a slightly different key name.
- The 20 few-shot examples were hand-crafted and kept completely separate from the 30 test tickets to prevent data leakage.

---

## Methodology / Approach

Three prompting strategies were tested on all 30 tickets using `llama3.1` via Ollama:

**Zero-Shot Prompting**
The LLM receives the tag list with descriptions and the ticket text — nothing else. No examples are given. The model classifies based entirely on its pre-trained language understanding. Output is requested as strict JSON (`{"tags": ["tag1", "tag2", "tag3"]}`) so it can be parsed reliably and compared against ground truth.

**Few-Shot Prompting**
The same structure as zero-shot, but with 20 hand-labeled examples inserted before the ticket (2 per category). These examples show the model what each category looks like in real customer language, anchoring it to the specific tag definitions in use and helping it separate similar-sounding categories like Billing vs Refund Request.

**Chain-of-Thought (CoT) Prompting**
The model is asked to reason step by step before classifying — first identify the customer's main problem, then what action they want from support, then select the top 3 tags. Writing out the reasoning step forces more deliberate processing and reduces confident misclassifications on ambiguous tickets.

**Evaluation metrics used:**
- **Top-1 Accuracy** — correct tag is the model's first prediction
- **Top-3 Accuracy** — correct tag appears anywhere in the top 3 predictions

---

## Key Findings

- Few-shot consistently outperformed zero-shot on Top-1 accuracy. The 20 labeled examples gave the model enough signal to distinguish categories that look similar in plain text, particularly Billing vs Refund Request and Account Access vs Password Reset.
- Chain-of-thought produced the most reliable answers on ambiguous tickets where the correct category was genuinely unclear. The reasoning step reduced confident wrong answers compared to both other approaches.
- Top-3 accuracy was noticeably higher than Top-1 across all three approaches. The correct tag appeared in the top 3 far more often than it ranked first — which suggests real support systems would benefit from showing agents all three predictions rather than just the top one.
- Some category pairs were consistently difficult regardless of approach: Billing and Refund Request tickets overlap heavily in customer language, as do Account Access and Password Reset. These pairs would likely need more examples or a finer tag system to separate reliably.
- `llama3.1` (4.9 GB) produced fewer JSON parsing failures and more coherent chain-of-thought reasoning compared to smaller models tested on the same prompts.
- The final output file `tagged_tickets_output.csv` stores all three approaches side by side for every ticket, making it straightforward to see exactly where each method agreed or disagreed.

---

## Files

```
Task 05/
├── task5_auto_tagging.ipynb    — Full notebook (17 cells, all three approaches)
├── support_tickets.csv         — Auto-generated when Cell 3 runs
├── tagged_tickets_output.csv   — Final output with all approaches side by side
└── README.md                   — This file
```

---

## How to Run

**Step 1 — Install Ollama and pull a model**
```bash
# Download from https://ollama.com and install, then:
ollama pull llama3.1
```

**Step 2 — Install Python dependencies**
```bash
pip install ollama pandas matplotlib seaborn scikit-learn
```

**Step 3 — Open the notebook in VS Code**

Open `task5_auto_tagging.ipynb` with the Jupyter extension installed. In Cell 2, confirm the model name matches what `ollama list` shows on your machine:
```python
MODEL = "llama3.1"
```
Then click **Run All** or run cells one by one with **Shift + Enter**.

> Expected total runtime: 8–12 minutes on a standard CPU (90 LLM inference calls — 30 tickets × 3 approaches).

---

## Possible Improvements

- Replace the synthetic dataset with real support tickets from a public source (e.g., the Customer Support on Twitter dataset on Kaggle) for more realistic evaluation numbers.
- Increase few-shot examples from 2 to 5 per category — more examples per class typically improves accuracy further, especially for overlapping categories.
- Add a confidence flag using the LLM's response consistency — running each ticket twice and checking if the top tag matches can surface low-confidence predictions for human review.
- Extend to multi-label classification where a single ticket can belong to more than one primary category at once.
- Test with a larger local model such as `mistral` to measure the accuracy ceiling for this prompt-engineering approach without any fine-tuning.
