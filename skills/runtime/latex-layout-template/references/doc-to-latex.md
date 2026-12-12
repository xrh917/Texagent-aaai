# Doc To LaTeX

Use this reference when the source is DOCX, PDF, an image, scanned pages, or another non-LaTeX document and the target is editable LaTeX/PDF.

## Classification

Determine:

- input type: DOCX, born-digital PDF, scanned PDF, image, or mixed;
- desired fidelity: semantic editable LaTeX, visual reconstruction, or both;
- page count and complex elements: tables, equations, figures, footnotes, headers/footers, multicolumn layout.

## Workflow

1. Extract text and page images. For DOCX, inspect document structure and media assets. For PDF/image, render pages before reconstructing.
2. Build a page/structure map: headings, paragraphs, lists, tables, figures, equations, captions, footnotes, page breaks, and repeated headers/footers.
3. Choose a minimal class and preamble that can represent the document without unnecessary packages.
4. Recreate content as editable LaTeX when reliable. Use extracted image assets only for figures or when OCR of a complex element is not trustworthy.
5. Compile, render the produced PDF, and compare against the source pages.
6. Repair layout issues locally: margins, heading levels, table widths, figure placement, equation wrapping, and page breaks.

## Quality Gate

- Text content is complete and in the right order.
- Tables are readable and aligned.
- Equations are editable when feasible and visually close when not.
- Figures and captions are present.
- Page layout is close enough for the task and all deviations are reported.
