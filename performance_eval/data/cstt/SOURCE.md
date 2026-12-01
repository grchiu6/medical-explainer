# CSTT Medical Sciences: A Fundamental Glossary (English-Hindi), 2010

- Publisher: Commission for Scientific and Technical Terminology (CSTT), Govt. of India
- Hosted on Bharatavani (CIIL): https://bharatavani.in/wp-content/DICTIONARIES/Dictionary-Book-22-05-2018/BVP-CIIL-CSTT-MEDICAL-SCIENCES-A-FUNDAMENTAL-GLOSSARY.pdf
- Downloaded 2026-11-30 as `cstt_medical_fundamental_glossary_2010.pdf` (76,430,914 bytes, 348 pages, gitignored).
- Scanned images, no text layer. Layout: one English column, one Hindi column, ~32 entries per page.

## Extraction (`python -m performance_eval.cstt_glossary`)

- `pages/pNNN.json`: per-PDF-page cache: Gemini 3.8 Flash transcription (`entries`, `page_number`, `header`) plus
  Tesseract 5.5 whole-page Hindi text (`tesseract_text`, model `hin.traineddata` from tessdata_best, 300 dpi, `--psm 6`).
- `cstt_glossary.jsonl`: merged entries (`en`, `en_synonyms`, `hi_variants`, raw text, `tess_agree`, pages).
- The scan's page order is scrambled: book pages 281–333 appear as even pages near the front and odd pages at the end.
  Order doesn't matter for a term list; `build` checks that every printed page number is present.
