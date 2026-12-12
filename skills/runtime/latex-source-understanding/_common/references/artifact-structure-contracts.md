# Artifact Structure Contracts

Use this reference when a LaTeX authoring task asks for a nontrivial editable artifact: equation blocks, tables, algorithms, diagrams, visual reconstructions, or multi-part scientific explanation blocks.

## Core Contract

Before writing LaTeX, write a compact contract:

```text
component | expected structure | evidence | local style | validation
```

Track both meaning and shape. Shape includes count, order, grouping, nesting, labels, captions, cross-references, and visual constraints. Meaning includes symbols, variables, values, methods, datasets, metrics, assumptions, caveats, and claims.

Use local style as a constraint, not a reason to ignore the requested structure. If local style conflicts with the request, keep the requested artifact bounded and note the conflict.

## Equations and Math Blocks

Use a formula tree before writing:

```text
line | mathematical role | left side | right side structure | bound symbols | source evidence | numbering/ref need
```

Check:

- every introduced symbol is defined locally or already defined in evidence;
- local notation, macros, operators, accents, subscripts, and set names are preserved;
- multi-line relationships keep their logical roles instead of being compressed into one vague equation;
- a formula that must be referenced is in a referenceable environment and has a local-style label;
- purely visual similarity does not replace semantic structure: fractions, roots, cases, matrices, superscripts, subscripts, operators, limits, and alignment points must carry the same meaning;
- starred or unnumbered forms are used only when the artifact does not need a reference.

For image/PDF formula reconstruction, first identify the visible formula tree from the image, then reconcile symbols with nearby text or repository definitions before writing.

## Tables and Matrices

Use a table matrix before writing:

```text
row group | row meaning | column group | column meaning | cell content source | span/merge need
```

Check:

- row and column counts, groupings, header levels, and spans match the requested or visible structure;
- each cell maps to evidence, a prompt-provided value, or an explicit unknown;
- numeric values keep units, signs, precision, comparison direction, and conditions;
- long text cells are planned for the target width rather than left to overflow;
- captions, labels, notes, and references follow nearby table style;
- tables remain editable LaTeX, not images or pre-rendered screenshots.

When a table is large or has grouped headers, validate the source matrix separately from typographic choices. A table can compile and still fail if rows are missing, headers are flattened incorrectly, or text overlaps.

## Algorithms and Procedures

Use a step contract:

```text
step | role | input/output state | evidence | notation | validation
```

Check:

- inputs, outputs, initialization, loop conditions, updates, stopping criteria, and returned objects are grounded in evidence;
- step order follows the method or code path rather than a generic algorithm template;
- variable names match local notation or code identifiers where appropriate;
- prose, pseudocode, and equations do not disagree about the same object.

## Diagrams and TikZ Artifacts

Use a node and edge inventory before writing:

```text
node/edge | role | label text | source evidence | grouping/layer | visual relation
```

Check:

- each required node, edge, group, layer, and direction is present;
- node labels are specific to the artifact evidence, not generic substitutes;
- diagram text matches local terminology, math notation, and capitalization style;
- arrows and groupings reflect real data, method, proof, or implementation flow;
- captions and labels follow local figure style;
- the artifact is native editable LaTeX/TikZ when that is the requested output.

If the task supplies a reference image, reconstruct the logical diagram structure rather than tracing pixels. Keep enough visual similarity for orientation, but prioritize editable nodes, edges, grouping, and labels.

## Visual Reconstruction

For screenshot or PDF-to-LaTeX tasks, separate visual evidence from source evidence:

```text
visible element | structure inferred | semantic meaning | source/evidence reconciliation | LaTeX target
```

Check:

- crop boundaries are respected; do not import surrounding text into the reconstructed artifact unless asked;
- visible layout is converted into editable LaTeX structure;
- ambiguous glyphs are resolved from context when possible and marked uncertain when not;
- captions, labels, and refs are generated only when requested or required by the insertion context;
- final LaTeX is judged by structural and semantic fidelity, not pixel identity.

## Render-Aware Validation

Compilation is a gate, not proof of quality. When the task involves tables, diagrams, dense formulas, multi-column layouts, CJK text, visual reconstruction, or publication-ready layout, inspect the rendered PDF page or image when possible.

Look for:

- text overflow, clipping, overlap, unreadably small text, stranded captions, or floats in implausible positions;
- table rows or headers colliding after scaling or wrapping;
- diagram labels overlapping nodes or edges;
- math lines extending beyond margins;
- missing glyphs, broken CJK rendering, or font substitutions that change readability.

If rendering is impossible, run source-level layout checks and report the remaining visual risk explicitly.
