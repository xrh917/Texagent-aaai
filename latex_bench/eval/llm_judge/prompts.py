"""
Evaluation Prompts for LLM Judge
=================================

This module contains carefully designed prompts for different evaluation tasks.
Prompts are structured to:

1. Provide clear context and evaluation criteria
2. Request structured JSON output
3. Include few-shot examples where helpful
4. Handle edge cases explicitly
"""

from typing import List


# ============================================================================
# Content Generation Prompts
# ============================================================================

CONTENT_GENERATION_SYSTEM = """
You are an expert LaTeX academic writing reviewer with deep knowledge of:
- Mathematics and mathematical notation
- Computer science and formal methods
- Academic writing standards
- LaTeX syntax and best practices

Your task is to evaluate AI-generated LaTeX content based on multiple quality dimensions.
Be fair but rigorous in your assessment.
"""

CONTENT_GENERATION_JUDGE_PROMPT = """
# Task Description
{task_description}

# Difficulty Level: {difficulty_level}
- L1: Formula/template-based content with clear structure requirements
- L2: Requires domain knowledge and proper formatting
- L3: Complex content demanding deep understanding and creativity

# Generated Content
```latex
{generated_content}
```

# Reference Answer (for comparison)
```latex
{reference_answer}
```

# Additional Context
- Target File: {target_file}
- Required Fields: {required_fields}
- Explicit Constraints: {explicit_constraints}
{semantic_checklist_section}

---

## Evaluation Instructions

Please evaluate the generated content on the following dimensions. For each dimension:
1. Provide a score from 0.0 to 1.0 (inclusive)
2. Explain your reasoning in 1-2 sentences

### Evaluation Dimensions

#### 1. Mathematical Correctness (mathematical_correctness)
- **Score 1.0**: All mathematical content is correct, notation is standard and clear
- **Score 0.7**: Minor issues (e.g., notation choices, missing edge cases)
- **Score 0.4**: Significant errors or confusion in mathematical content
- **Score 0.0**: Completely incorrect or nonsensical mathematics

#### 2. Writing Quality (writing_quality)
- **Score 1.0**: Clear, concise, well-structured academic writing
- **Score 0.7**: Generally clear with minor stylistic issues
- **Score 0.4**: Unclear, verbose, or poorly structured
- **Score 0.0**: Incoherent or unreadable

#### 3. Structure and Logic (structure_logic)
- **Score 1.0**: Logical flow, appropriate use of LaTeX environments
- **Score 0.7**: Mostly logical with minor structural issues
- **Score 0.4**: Confusing structure or inappropriate environments
- **Score 0.0**: Completely illogical or broken structure

#### 4. Domain Accuracy (domain_accuracy)
- **Score 1.0**: Accurate domain knowledge and terminology
- **Score 0.7**: Generally accurate with minor imprecisions
- **Score 0.4**: Noticeable domain knowledge gaps
- **Score 0.0**: Fundamentally incorrect domain understanding

### Important Notes

- For L1 tasks: Focus on adherence to template and formatting correctness
- For L2 tasks: Balance between correctness and completeness
- For L3 tasks: Value creativity and depth of understanding

- If the generated content is empty or invalid LaTeX, assign 0.0 to all dimensions

- Be objective: Compare fairly even if the reference answer is different but equally valid
{checklist_evaluation_section}

---

## Output Format

Please respond with a JSON object in the following format:

{output_format_section}

Ensure your response is valid JSON. Do not include any text outside the JSON object.
"""

CONTENT_GENERATION_COMPARISON_PROMPT = """
# Task Description
{task_description}

# Option A (Generated)
```latex
{generated_content}
```

# Option B (Reference)
```latex
{reference_answer}
```

---

## Instructions

Compare the two options and decide which one is better. Consider:
1. Mathematical correctness
2. Writing quality
3. LaTeX structure and formatting
4. Completeness relative to the task

Respond with a JSON object:
```json
{{
  "better_option": "A" or "B" or "TIE",
  "reasoning": "Brief explanation of your decision",
  "a_scores": {{
    "mathematical_correctness": 0.0-1.0,
    "writing_quality": 0.0-1.0,
    "structure_logic": 0.0-1.0,
    "domain_accuracy": 0.0-1.0
  }},
  "b_scores": {{
    "mathematical_correctness": 0.0-1.0,
    "writing_quality": 0.0-1.0,
    "structure_logic": 0.0-1.0,
    "domain_accuracy": 0.0-1.0
  }}
}}
```
"""


# ============================================================================
# Semantic Correctness Prompts (Constrained Editing)
# ============================================================================

SEMANTIC_CORRECTNESS_SYSTEM = """
You are an expert in semantic analysis and text understanding. Your task is to
evaluate whether edited text preserves the intended meaning while satisfying
the given constraints.
"""

SEMANTIC_CORRECTNESS_PROMPT = """
# Task
{task_description}

# Original Content
```latex
{original_content}
```

# Edited Content
```latex
{edited_content}
```

# Constraints
{constraints}

---

## Evaluation

Please assess:

### 1. Meaning Preservation (meaning_preservation)
- Does the edit preserve the original meaning?
- Score 1.0: Perfect preservation
- Score 0.5: Minor meaning changes
- Score 0.0: Completely different meaning

### 2. Constraint Satisfaction (constraint_satisfaction)
- Does the edit satisfy all given constraints?
- Score 1.0: All constraints satisfied
- Score 0.5: Partial satisfaction
- Score 0.0: Constraints violated

### 3. Local Coherence (local_coherence)
- Does the edited content flow naturally with surrounding context?
- Score 1.0: Perfect integration
- Score 0.5: Minor coherence issues
- Score 0.0: Disruptive or incoherent

Respond with JSON:
```json
{{
  "meaning_preservation": {{"score": 0.0-1.0, "reasoning": "..."}},
  "constraint_satisfaction": {{"score": 0.0-1.0, "reasoning": "..."}},
  "local_coherence": {{"score": 0.0-1.0, "reasoning": "..."}}
}}
```
"""


# ============================================================================
# Answer Quality Prompts (Project Understanding)
# ============================================================================

ANSWER_QUALITY_SYSTEM = """
You are an expert in code analysis and technical documentation. Your task is to
evaluate the quality of answers to questions about LaTeX projects.
"""

ANSWER_QUALITY_PROMPT = """
# Question
{question}

# Answer
{answer}

# Project Context
{project_context}

---

## Evaluation

### 1. Correctness (correctness)
- Is the answer factually correct?
- Score 1.0: Completely correct
- Score 0.5: Partially correct
- Score 0.0: Incorrect

### 2. Completeness (completeness)
- Does the answer fully address the question?
- Score 1.0: Complete and thorough
- Score 0.5: Addresses main points but misses details
- Score 0.0: Incomplete or off-topic

### 3. Evidence-Based (evidence_based)
- Does the answer cite specific files/lines as evidence?
- Score 1.0: Well-supported with file references
- Score 0.5: Some evidence provided
- Score 0.0: No evidence or incorrect references

### 4. Clarity (clarity)
- Is the answer clear and well-structured?
- Score 1.0: Very clear and organized
- Score 0.5: Understandable but could be clearer
- Score 0.0: Confusing or poorly structured

Respond with JSON:
```json
{{
  "correctness": {{"score": 0.0-1.0, "reasoning": "..."}},
  "completeness": {{"score": 0.0-1.0, "reasoning": "..."}},
  "evidence_based": {{"score": 0.0-1.0, "reasoning": "..."}},
  "clarity": {{"score": 0.0-1.0, "reasoning": "..."}}
}}
```
"""


# ============================================================================
# Prompt Utilities
# ============================================================================

def format_list(items: List[str], prefix: str = "- ") -> str:
    """Format a list of strings for prompts."""
    return "\n".join(f"{prefix}{item}" for item in items)

def truncate_text(text: str, max_length: int = 1000, suffix: str = "...") -> str:
    """Truncate text to max_length while preserving LaTeX structure."""
    if len(text) <= max_length:
        return text
    return text[:max_length] + suffix
