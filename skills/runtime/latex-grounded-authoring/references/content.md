# Writing and translation

## Ground new content in the paper

Reuse the surrounding notation, macros, and terminology. Look up missing facts by heading, symbol, label, or distinctive phrase. Keep model variants, datasets, metrics, conditions, and experimental settings distinct. Each scientific claim in a table needs its own support, including claims about what a check guarantees. Leave unsupported details out or identify them as uncertain.

When condensing equations or algorithms, preserve units, domains, quantifiers, candidate indices, boundary cases, and update order. Retain meaningful caps, piecewise branches, tie breaks, and empty-set behavior. Describe an audit in the paper's own concepts. State any necessary assumptions for a derivation and distinguish its conclusions from statements in the source.

## Translate the requested text

Use the nearby text to resolve terms. Preserve formulas, units, environments, labels, citation keys, macros, and literal technical identifiers. Match established translations and the project's existing build setup. A language-specific dependency change requires both a concrete build need and room within the task scope.

## Keep LaTeX readable

Use a requested environment when the user specifies one. A display such as `\[\begin{aligned}…\end{aligned}\]` can arrange several unnumbered relations. Use `equation` around `aligned` when a single numbered block is wanted. Break at logical operators and align comparable terms.

Fit tables to the local `\linewidth`, including column padding. Use paragraph columns or `tabularx` if the project already supports it. For content that must appear in a fixed reading order, a nonfloating table may suit the task if captions and numbering are not required. In two-column layouts, a `table*` takes both columns and can land on a later page. Check the float and the surrounding text before accepting it. Prefer natural breaks and useful column widths before reducing the font size.
