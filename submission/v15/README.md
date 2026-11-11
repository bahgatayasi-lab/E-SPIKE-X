# E-SPIKE-X: Elsevier LaTeX source release v0.15

## Status: complete editorial source; compilation/visual release gate remains

This source set reorganizes the jointly reviewed v0.14 evidence into a journal-style paper and replacement supplement. Numerical results, fitted models and controller settings are not changed. The original and revised project stages are reconciled in `PROVENANCE_AND_HISTORY.md`.

**At authoring time, the assistant's local execution service returned ClientError. These sources have NOT been locally compiled or visually inspected as PDF pages. Do not describe them as a successfully compiled or fully submission-verified PDF.** The provided build script performs compilation and mechanical checks and renders page previews when run. Authors must still inspect every rendered page. Successful compilation alone is not visual approval.

No journal has been selected. `elsarticle` with numeric `elsarticle-num` references is an Elsevier-compatible starting point, not an assertion that every Elsevier or Springer journal has identical limits or requirements. The manuscript body, tables and bibliography are modular for later adaptation. A Springer-specific template has not been claimed or supplied.

## Main files

| File | Purpose |
|---|---|
| `main.tex` | Identified Elsevier preprint with line numbering; default entry point. |
| `main_reading.tex` | Same paper without line numbers for author reading. |
| `main_anonymous.tex` | Blinded PDF entry point. The raw source folder itself still contains identifying files; use the sanitized ZIP produced by the builder for a blinded source submission. |
| `paper_content.tex` | Full scientific text. |
| `tables.tex` | Editable table definitions, including supporting historical-corrected tables. |
| `figures.tex` | Eight vector figure definitions. |
| `diagram_architecture.tex` | Final architecture refinement showing multiplication of the residual by the gate; overrides the initial figure definition. |
| `references.bib` | Original 26 references plus four targeted primary methodological sources. |
| `supplement.tex` | Replacement supplement: implementation, adapter map, diagnostics, original operation, full implemented MPC equations and audit boundaries. |
| `authors.tex`, `titlepage.tex` | Author metadata transcribed from the supplied ASOC title page, with ORCIDs on the separate title page. |
| `declarations.tex` | Funding, CRediT, interests, access and accurate AI-assistance disclosure. |
| `declarations_anonymous.tex` | Sanitized declarations for the anonymous source build. |
| `highlights.txt` | Five short highlights; the builder checks the 85-character ceiling. |
| `COVER_LETTER_DRAFT.txt` | Author-facing generic draft; choose the journal and confirm submission declarations before sending. |
| `build_release.py` | Standard-library-only builder; needs a TeX installation and Poppler utilities. No research data, model weights, GPU or model retraining. |
| `Build_LaTeX_Package_Colab.ipynb` | Optional CPU Colab wrapper: upload the downloaded repository/source ZIP, then build the package. |
| `PROVENANCE_AND_HISTORY.md` | Author-facing reconciliation of v0.1--v0.14 and superseded ASOC/Measurement content. Not part of the blinded submission. |

The main paper has eight tables and eight figures; the supplement has eight tables. Every one of the eleven approved v0.14 tables is retained in the main text or supplement. New displays reorganize approved facts; no new experimental values or error bars are invented. The full per-seed/per-scenario machine-readable results remain in the existing evidence archives, not inside this small typesetting source set.

## Build locally or in Overleaf

1. Copy the contents of this folder into one project directory. Do not upload the entire research repository as a journal submission.
2. Use pdfLaTeX and BibTeX (or `latexmk -pdf main.tex`). Select `main.tex` as the main document; use `main_anonymous.tex` only for the blinded PDF.
3. Compile `supplement.tex` and `titlepage.tex` separately.
4. Inspect the PDF and the final compiler log. Overleaf may display a PDF even when the log contains errors.

To create flat source ZIPs, separate figure PDFs and QA previews with the supplied builder:

```bash
python build_release.py --source . --out /path/to/new/output_parent
```

The builder creates a new timestamped directory. It never reads GHI/image/forecast archives, alters model code or writes into a historical experiment folder. It does not overwrite an existing output directory. Expected tools: `latexmk`, `pdflatex`, `bibtex`, `kpsewhich`, `pdftoppm` and `pdftotext`. On Debian/Colab the notebook installs the standard TeX Live packages containing elsarticle, PGFPlots, standalone and Latin Modern.

## Builder outputs

- `E_SPIKE_X_Elsevier_Source_v15.zip`: identified source files, generated `.bbl`, standard class/style copies where found, and independently compiled vector figure PDFs, at one directory level.
- `E_SPIKE_X_Elsevier_Anonymous_Source_v15.zip`: separate sanitized source set with no author/title-page files or author-facing history. `main.tex` is an anonymous wrapper in this ZIP.
- `E_SPIKE_X_Author_Review_v15.zip`: compiled identified/reading/anonymous manuscripts, supplement, title page, highlights, compiler report and author-facing notes.
- Individual PDFs and figure PDFs under the timestamped build directory.
- `qa/` page PNGs for author inspection. These are QA intermediates, not journal upload items.
- `BUILD_REPORT.json`: compilation outcomes, unresolved-reference checks, warnings, file hashes, and `visual_review_completed: false`. Only an actual page-by-page review may change that status in an author release record.

All final journal source files must be at the same archive directory level. The builder excludes its nested QA/work directories from source ZIPs. No font files are redistributed.

## Submission gates still requiring the chosen journal / authors

- Select the target journal, scope fit, article type, abstract/word limits and reference style.
- Confirm whether review is single- or double-anonymized; do not submit the identified source set as blinded.
- Reconfirm names, affiliation spelling, CRediT, funding project, competing interests and the code-access plan from the author title page. Originality/exclusive consideration declarations are not inferred by the builder.
- Inspect every page, equation, table, figure, legend, caption and reference. Resolve overflow or compiler warnings that affect readability.
- Review the new figures and four added references as editorial additions to the approved scientific record.
- Supply any journal-specific forms or data repository identifiers; no DOI or public code release is invented.
- A graphical abstract is not included. Do not reuse the earlier unsupported 'images intervene only when needed' graphic. Journal-specific graphical-abstract requirements and AI/artwork policies must be checked separately.

## Official formatting/policy sources checked during preparation

- Elsevier LaTeX instructions: https://www.elsevier.com/researcher/author/policies-and-guidelines/latex-instructions
- Elsevier Editorial Manager LaTeX support: https://www.elsevier.support/publishing/answer/how-to-submit-a-latex-file-in-editorial-manager
- Elsevier generative AI policies for journals: https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals
- CTAN elsarticle package: https://ctan.org/pkg/elsarticle

The figures are deterministic vector schematics and plots faithful to retained numerical results, with source code supplied. They are not generative-image outputs, sky photographs or fabricated observations. AI assistance with code, analyses and writing is disclosed transparently rather than described as language editing alone.
