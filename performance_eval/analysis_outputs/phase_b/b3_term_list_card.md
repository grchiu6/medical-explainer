# B3 term list (data card)

- B1 English terms: 3000; kept with >= 1 Hindi variant: 2996 (val split: 150, 5%, seed 42)
- B1 variants: 6492 (from Gemini 5859, from CSTT 1366; a variant can have both)
- B1 terms linked to a CSTT entry: 889
- Random CSTT balance sample (pairs only, train): 2996 entries, 3770 variants
- Gemini–CSTT agreement (quality estimate, no human): 632/889 B1 terms that have variants from both sources share at least one variant (letter-level) = 71%

Filters: variants with < 3 Devanagari base letters or in the stoplist dropped (both sources); CSTT variants from OCR-disagreeing entries kept only when Gemini produced the same word.
