# Write the submission review

Follow the user's evidence scope and output format. Give the readiness verdict, target venue and mode, and evidence inspected. Put any evidence gaps in the fields the user provides.

## Explain each finding

Give the applicable requirement, the exact source line or PDF page, and the submission consequence. When a setting controls the result, cite the setting and trace it to the active class or style branch or the rendered output. Keep symptoms of the same cause in one finding. For example, if a camera-ready option exposes authors and changes the footer, show the option and the branches that produce both effects. Give the author a concrete change and a way to verify it when the format permits.

- `blocked` means a verified issue prevents compliant submission, such as an anonymity leak, failed build, missing required asset, severe PDF defect, or required placeholder.
- `minor issues` means the reviewed checks found only non-blocking issues.
- `ready` means the required checks in scope support readiness. If a required check lacks evidence, state what is missing and limit the verdict to what was checked.

Establish the target track and policy before treating identifying details as a defect. A citation verifier's unavailable result is an evidence gap. Report a citation defect when the source or publication record establishes the problem.

## Resolve required checks

When the audit ran, use `agent_review_queue` and `final_report_closure_gate.required_modules` from `submission_review_audit.yaml`. Confirm candidates against source or PDF evidence. Account for required checks with a status, evidence source, and brief result.

Use `script_checked` when automatic evidence settles the check and `agent_reviewed` after checking it in context. Use `unavailable_with_reason` for missing evidence, `out_of_scope` for excluded checks, and `human_decision` for questions requiring author knowledge or judgment. For an outstanding item, say what evidence or decision would resolve it.
