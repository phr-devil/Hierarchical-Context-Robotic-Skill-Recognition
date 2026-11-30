# Manuscript working copy

`PAPER_FRAMEWORK.docx` is the English framework prepared for the target
journal. It is a structured draft with "Core content", "Frozen sources" and
caption-skeleton paragraphs, **not** a submitted manuscript. The root
`PAPER_FRAMEWORK.docx` in the private workspace is unchanged; this copy exists
only to carry the one wording correction listed below.

Correction applied in this candidate: the integrity sentence now says that
prediction hashes were verified "before labels were used for scoring". The
previous wording, "before labels were read", does not describe the ported
`scripts/30_score.py`, which loads the grid file before checking hashes.

Author list, abstract finalisation and full prose remain outside the current
authorisation. `CITATION.cff` keeps its explicit placeholder and must be
updated before any public release of the manuscript.
