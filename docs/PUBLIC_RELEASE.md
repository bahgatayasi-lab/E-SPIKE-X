# Public release v0.19.0

This release accompanies manuscript **v0.19**, with the four approved authors
listed in `CITATION.cff`. It publishes the software and evidence subset rather than
the manuscript or editorial correspondence.

## Scientific continuity
The manuscript's changes from v0.18 to v0.19 were editorial and author-information
updates. S1 and D1 in the approved v0.19 author archive were identical to their
v0.18-named originals. The public release preserves all manifested computational
payloads and gives the download archives version-neutral publication names.

Original source-only S1 SHA-256:
`e9ed556703a9d1b587c906b35dd67d4b8e2d6973a5346047642856f1f56a72f2`

Original numerical D1 SHA-256:
`81e75c5bb3410d10b079aeadb530df3371d6c34c7a36c85de400b7d2364c01fa`

The public ZIP checksums differ because README and release metadata were updated.
Their payload identities remain recorded in `SOURCE_MANIFEST.json` and
`DATA_MANIFEST.json` inside the archives.

## Repository changes
- Keep the functional workflow structure and the original scientific source.
- Add archived figure source/input files and their explicit integrity manifest.
- Make S1 and D1 available as release assets with checksums and content manifests.
- Update the README, data-access documentation and four-author citation metadata.
- Remove redundant maintenance staging copies from the active tree, not Git history.
- Keep manuscript PDFs/LaTeX, biographies/photos, letters, reviewer correspondence
  and detector reports out of the active tree and the public release assets.

## Validation boundary
Archive paths, duplicates, checksums, Python syntax and source identities are
verified; selected credential-pattern and unwanted-file checks are also run.
These scans are not an exhaustive security certification or new peer review.
No model fitting, frozen inference, calibration or full operational campaign is
performed for this publication. Downloadability is not a claim that the subset
alone reproduces every reported result. No journal acceptance or permanent DOI
is claimed.

The archived protocols retain the actual scientific development chronology,
including retrospective development and frozen later-month evaluation.
