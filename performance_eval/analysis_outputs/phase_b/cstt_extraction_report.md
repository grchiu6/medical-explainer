# CSTT glossary extraction

- Source: `cstt_medical_fundamental_glossary_2010.pdf` (348 PDF pages); output `performance_eval/data/cstt/cstt_glossary.jsonl`.
- Glossary pages: 334; non-glossary pages (cover/preface/blank): 14 [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 348].
- Printed page numbers 1–334; missing: none; seen twice: none; unreadable page number: 0 page(s).
- Entries: 10712; Hindi variants: 14208; unique English terms: 10688.
- Tesseract agrees with Gemini's Hindi: 8652/10712 (80.8%). Disagreements are flagged (`tess_agree: false`), not dropped: in the pilot about 1 in 3 was a real Gemini misreading, the rest Tesseract errors.
