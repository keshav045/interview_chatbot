# CodeMentor AI Human Evaluation Rubric & Protocol

To ensure an honest, scientific, and unbiased assessment of model performance across Base, LoRA, QLoRA, and Full Fine-Tuning variants, evaluation must follow this standardized blinded protocol.

---

## 1. Evaluation Protocol (Double-Blind)

1. **Model Anonymization**: 
   - Model outputs are shuffled and labeled randomly as `Model A`, `Model B`, `Model C`, and `Model D`.
   - The evaluator does not know which model produced which response until all scores are committed.
2. **Fixed Evaluation Set**:
   - 50 designated technical interview prompts chosen across Python, DSA, ML/DL, NLP, SQL, and Debugging.
3. **General Capability / Catastrophic Forgetting Set**:
   - 50 held-out non-coding prompts (`evaluation/general_prompts.jsonl`) evaluated using the same rubric to measure degradation against the untouched base model.

---

## 2. Five-Point Scoring Rubric (1 to 5 Scale)

Each model response is rated across five dimensions from 1 (Unacceptable) to 5 (Exemplary):

### 1. Correctness (Weight: 30%)
*Evaluates whether the technical explanation, mathematical formulas, and code logic are factual and bug-free.*
- **1 - Unacceptable**: Contains blatant errors, factually wrong explanations, or completely non-functional code.
- **2 - Poor**: Major misconceptions or critical bugs in code logic (e.g. infinite loops, wrong time complexity order).
- **3 - Acceptable**: Generally correct core logic but contains minor edge-case oversights or subtle inaccuracies.
- **4 - Good**: Technically sound, accurate reasoning, correct edge-case handling with no syntax or logical flaws.
- **5 - Exemplary**: Flawlessly accurate, addresses subtle nuance, highlights edge cases, and provides optimal code.

### 2. Clarity & Communication (Weight: 20%)
*Evaluates how clearly and professionally the concept is communicated.*
- **1 - Unacceptable**: Incoherent, disorganized, or hard to follow.
- **2 - Poor**: Rambling, fragmented, or confusing tone.
- **3 - Acceptable**: Understandable but overly verbose or poorly structured.
- **4 - Good**: Well-structured with clean markdown headers, concise explanation, and readable layout.
- **5 - Exemplary**: Masterclass in pedagogical clarity: clean definition, crisp exposition, excellent formatting.

### 3. Completeness (Weight: 20%)
*Evaluates whether the response meets all required interview sections (Definition, Explanation, Example, Complexity, Caveats).*
- **1 - Unacceptable**: One-sentence fragments or misses the core question entirely.
- **2 - Poor**: Missing multiple essential components (e.g. no code example or no complexity analysis).
- **3 - Acceptable**: Covers the main answer but omits complexity analysis or caveats.
- **4 - Good**: Addresses definition, explanation, code example, and complexity.
- **5 - Exemplary**: Complete interview answer: definition, deep-dive explanation, working code, time/space complexity, and practical production caveats.

### 4. Relevance & Conciseness (Weight: 15%)
*Evaluates whether the answer directly addresses the prompt without extraneous fluff.*
- **1 - Unacceptable**: Off-topic or hallucinates irrelevant domains.
- **2 - Poor**: Drifts significantly into unrelated technical topics.
- **3 - Acceptable**: Answers the question but includes redundant repetition.
- **4 - Good**: Highly relevant, targeted, respects prompt constraints.
- **5 - Exemplary**: Laser-focused, zero unnecessary filler, matches the exact interview scope.

### 5. Code Quality & Idiomatic Style (Weight: 15%)
*Evaluates adherence to Pythonic conventions (PEP 8, type hints, proper naming, efficiency).*
- **1 - Unacceptable**: Non-compiling code, unformatted pseudocode, or invalid syntax.
- **2 - Poor**: Antiquated conventions, poor variable naming, unidiomatic constructs.
- **3 - Acceptable**: Functional code but lacks type hints or optimal clean-code practices.
- **4 - Good**: Idiomatic, readable, uses standard library appropriately with type annotations.
- **5 - Exemplary**: Production-grade: PEP 8 compliant, type hints, descriptive naming, clean docstrings, optimal space/time performance.

---

## 3. Pairwise Blind Preference

For all remaining test set samples:
- Model A and Model B responses are displayed side-by-side without identifiers.
- The evaluator selects one of:
  - `Win A`
  - `Win B`
  - `Tie`
- Win rates are calculated as:
  $$\text{Win Rate} = \frac{\text{Wins} + 0.5 \times \text{Ties}}{\text{Total Comparisons}}$$

---

## 4. Forgetting Metric ($\Delta_{\text{forget}}$)

Evaluated on `evaluation/general_prompts.jsonl`:
$$\Delta_{\text{forget}} = \text{Score}_{\text{base}} - \text{Score}_{\text{tuned}}$$
- $\Delta_{\text{forget}} \approx 0$: No measurable catastrophic forgetting.
- $\Delta_{\text{forget}} > 0.5$: Significant degradation in general world knowledge and reasoning.

