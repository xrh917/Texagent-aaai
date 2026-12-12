# Project Understanding Validator 实现

## 问题

当前 RULE_CHECKERS 中没有对应新 V2 cases 的 checker。

## 解决方案

为每个 V2 case 创建专门的 checker 函数。

## Checker 设计原则

### 1. 明确检查标准

每个 checker 必须明确：
- 检查什么（字段存在性、值匹配、格式正确性）
- 通过标准（count >= X, string == "xxx"）
- 失败原因（"只找到X个，期望Y个"）

### 2. 与 success_conditions 对齐

```python
# case 中:
success_conditions: ["figures count >= 5", "all labels start with 'fig:'"]

# checker 中:
def check_figure_inventory(case, answer):
    figs = answer.get("figures", [])

    # 检查数量
    count_ok = len(figs) >= 5

    # 检查label格式
    labels_ok = all(f.get("label", "").startswith("fig:") for f in figs)

    score = 0.5 * count_ok + 0.5 * labels_ok
    passed = count_ok and labels_ok

    return {
        "passed": passed,
        "score": score,
        "reason": f"found {len(figs)} figures, {sum(1 for f in figs if f.get('label','').startswith('fig:'))} have valid labels"
    }
```

### 3. 允许合理的容错

```python
# 数量检查允许 80% 通过率
count_ok = len(found) >= len(expected) * 0.8

# 字符串检查允许模糊匹配
import re
if expected in answer or re.sub(r'\s+', '', expected) in answer:
    passed = True
```

## V2 Case 需要的 Checker

### pu_0001: figure_inventory

```python
def check_figure_inventory_v2(case: Dict, answer: Any) -> Dict:
    gold = case.get("gold_answer", {})
    expected_figures = gold.get("figures", [])

    ans_figures = answer.get("figures", [])

    # 提取所有 label
    ans_labels = {f.get("label") for f in ans_figures if f.get("label")}
    gold_labels = {f.get("label") for f in expected_figures if f.get("label")}

    # 检查覆盖率
    coverage = len(ans_labels & gold_labels) / max(len(gold_labels), 1)

    # 检查字段完整性
    has_all_fields = all(
        f.get("label") and f.get("file") and f.get("caption_first_chars")
        for f in ans_figures
    )

    score = 0.6 * coverage + 0.4 * has_all_fields
    passed = score >= 0.6

    return {
        "passed": passed,
        "score": round(score, 3),
        "reason": f"found {len(ans_labels)}/{len(gold_labels)} figures, field completeness: {has_all_fields}"
    }
```

### pu_0002: package_inventory

```python
def check_package_inventory_v2(case: Dict, answer: Any) -> Dict:
    gold = case.get("gold_answer", {})
    expected_packages = gold.get("packages", [])

    ans_packages = answer.get("packages", [])

    # 提取所有 package names
    ans_names = {p.get("name") for p in ans_packages if p.get("name")}
    gold_names = {p.get("name") for p in expected_packages if p.get("name")}

    # 检查覆盖率
    coverage = len(ans_names & gold_names) / max(len(gold_names), 1)

    # 检查字段完整性
    has_all_fields = all(
        p.get("name") and p.get("file")
        for p in ans_packages
    )

    score = 0.6 * coverage + 0.4 * has_all_fields
    passed = score >= 0.6

    return {
        "passed": passed,
        "score": round(score, 3),
        "reason": f"found {len(ans_names)}/{len(gold_names)} packages, field completeness: {has_all_fields}"
    }
```

### pu_0003: bibliography_basic

```python
def check_bibliography_basic_v2(case: Dict, answer: Any) -> Dict:
    gold = case.get("gold_answer", {})
    expected_files = gold.get("bib_files", [])

    ans_files = answer.get("bib_files", [])

    # 检查是否找到所有文件
    ans_filenames = {f.get("filename") for f in ans_files}
    gold_filenames = {f.get("filename") for f in expected_files}

    # 检查覆盖率
    files_ok = ans_filenames == gold_filenames

    # 检查 entry_count（允许 ±10% 误差）
    entry_ok = True
    for ans_f, gold_f in zip(ans_files, expected_files):
        ans_count = ans_f.get("entry_count", 0)
        gold_count = gold_f.get("entry_count", 0)
        if gold_count > 0:  # 只有 gold 有值时才检查
            tolerance = max(5, int(gold_count * 0.1))
            entry_ok = entry_ok and abs(ans_count - gold_count) <= tolerance

    passed = files_ok and entry_ok

    return {
        "passed": passed,
        "score": 0.8 if files_ok else 0.4,
        "reason": f"files: {ans_filenames}, entry counts: {[f.get('entry_count') for f in ans_files]}"
    }
```

### pu_0004: label_ref_analysis

```python
def check_label_ref_analysis_v2(case: Dict, answer: Any) -> Dict:
    gold = case.get("gold_answer", {})
    expected_labels = gold.get("labels", [])

    ans_labels = answer.get("labels", [])

    # 提取所有 keys
    ans_keys = {l.get("key") for l in ans_labels if l.get("key")}
    gold_keys = {l.get("key") for l in expected_labels if l.get("key")}

    # 检查覆盖率
    coverage = len(ans_keys & gold_keys) / max(len(gold_keys), 1)

    # 检查字段完整性
    has_all_fields = all(
        l.get("key") and l.get("file") and l.get("type")
        for l in ans_labels
    )

    score = 0.6 * coverage + 0.4 * has_all_fields
    passed = score >= 0.5

    return {
        "passed": passed,
        "score": round(score, 3),
        "reason": f"found {len(ans_keys)}/{len(gold_keys)} labels, field completeness: {has_all_fields}"
    }
```

### pu_0005: theorem_environment

```python
def check_theorem_environment_v2(case: Dict, answer: Any) -> Dict:
    gold = case.get("gold_answer", {})
    expected_envs = gold.get("theorem_envs", [])

    ans_envs = answer.get("theorem_envs", [])

    # 提取所有 names
    ans_names = {e.get("name") for e in ans_envs if e.get("name")}
    gold_names = {e.get("name") for e in expected_envs if e.get("name")}

    # 检查覆盖率
    coverage = len(ans_names & gold_names) / max(len(gold_names), 1)

    # 检查 declared_via 字段的值
    has_valid_decl = all(
        e.get("declared_via") in ["\\declaretheorem", "\\newtheorem", "\\newtheorem*"]
        for e in ans_envs
    )

    score = 0.5 * coverage + 0.5 * has_valid_decl
    passed = score >= 0.5

    return {
        "passed": passed,
        "score": round(score, 3),
        "reason": f"found {len(ans_names)}/{len(gold_names)} environments, declared_via valid: {has_valid_decl}"
    }
```

### pu_0006: author_extraction

```python
def check_author_extraction_v2(case: Dict, answer: Any) -> Dict:
    gold = case.get("gold_answer", {})
    expected_authors = gold.get("authors", [])

    ans_authors = answer.get("authors", [])

    # 检查是否找到所有作者（允许前5个匹配，因为可能顺序不同）
    coverage = len(set(ans_authors) & set(expected_authors)) / max(len(expected_authors), 1)

    # 检查是否全是字符串
    all_strings = all(isinstance(a, str) for a in ans_authors)

    score = 0.7 * coverage + 0.3 * all_strings
    passed = score >= 0.6

    return {
        "passed": passed,
        "score": round(score, 3),
        "reason": f"found {len(set(ans_authors) & set(expected_authors))}/{len(expected_authors)} authors, all_strings: {all_strings}"
    }
```

## 更新 RULE_CHECKERS 映射

```python
RULE_CHECKERS = {
    # ... 原有 checkers ...

    # V2 cases
    "figure_inventory": check_figure_inventory_v2,
    "package_inventory": check_package_inventory_v2,
    "bibliography_basic": check_bibliography_basic_v2,
    "label_ref_analysis": check_label_ref_analysis_v2,
    "theorem_environment": check_theorem_environment_v2,
    "author_extraction": check_author_extraction_v2,
}
```

## 验证 Hint 改进

改进后的 validator_hint 应该：

```yaml
pu_0001:
  validator_hint:
    - figure_coverage: 找到的labels >= 80%
    - field_completeness: 所有figure有label/file/caption_first_chars

pu_0002:
  validator_hint:
    - package_coverage: 找到的packages >= 80%
    - field_completeness: 所有package有name/file

pu_0003:
  validator_hint:
    - file_match: 必须找到 full.bib 和 bibli.bib
    - entry_count: bibli.bib entry_count 在 58-72 之间 (65 ± 10%)

pu_0004:
  validator_hint:
    - label_coverage: 找到的labels >= 80%
    - field_completeness: 所有label有key/file/type

pu_0005:
  validator_hint:
    - env_coverage: 找到的environments >= 80%
    - declared_via_valid: declared_via必须是 \\declaretheorem 或 \\newtheorem 或 \\newtheorem*

pu_0006:
  validator_hint:
    - author_coverage: 找到的authors >= 80%
    - all_strings: 所有author是字符串
```
