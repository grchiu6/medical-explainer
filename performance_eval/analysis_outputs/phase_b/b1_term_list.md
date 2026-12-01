# B1 English term list

Terms: 3000 ({'ncert_en|medmcqa': 735, 'medmcqa': 1500, 'ncert_en': 765}). Built from NCERT English science 6-10 + biology 11-12 and a seeded
2,000-question sample of MedMCQA train (Gemini extraction), MedMCQA terms ranked by document frequency over
the full train split; top 1500 NCERT + top 1500 MedMCQA-only terms (df >= 1, generic words
excluded; MedMCQA 'rt'-deletion artifacts such as aery -> artery repaired). MILU was not an input.

## Coverage (descriptive; computed after the list was frozen, no filtering)

- Of the 388 test items (English Gemini translation): 376 contain at least one listed term.
- Of the 21 Phase A terminology items: 21 contain a listed term.

Gemini running total after B1: $3.54
