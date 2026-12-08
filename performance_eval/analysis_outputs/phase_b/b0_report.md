# Phase B0: direction pre-checks

Design: `performance_eval/docs/2026-11-30-phase-b-term-pair-sft-design.md` (B0). Model: HiMed-8B, greedy,
default Hindi system message. Terms come from the test items; diagnostic only, nothing was trained on them.

## B0.1 Term probe

| group | n | correct | % | no Response (cut off while thinking; scored wrong) |
|---|---|---|---|---|
| error | 24 | 8 | 33.3% | 0 |
| comparison | 24 | 10 | 41.7% | 0 |

Fisher's exact test p = 0.7661. **Reading: inconclusive (n = 24 per group).**

Comparison-group terms and accepted answers: single LLM rater, written before the probe ran. Many comparison
terms sit in distractor options, while error-group terms carry the answer.

## B0.2 Inline glosses in the prompt

| baseline | glossed | Δ | flips (+/−) | McNemar p | n paired | gloss failures excluded | glossed unparseable |
|---|---|---|---|---|---|---|---|
| 63.3% | 70.0% | +6.7 pp | +50 / −24 | 0.003372 | 387 | 1 | 4.7% |

**Verdict (fixed bar: significant and Δ > 0 = support; ≥ 70% = strong support): strong support.**

Both arms are re-scored here with the current scorer, so the baseline may differ slightly from older reports.
Gemini chose which words to gloss (single LLM, no human check); it also glossed some common words.

## Probe responses

| group | term | accepted | Response | correct |
|---|---|---|---|---|
| error | अवतल | concave / कॉनकेव / कोंकेव | SCOLIOSIS. | ✗ |
| error | उत्तल | convex / कॉन्वेक्स / कोन्वेक्स | REFRACTIVE ERROR. | ✗ |
| error | यौवनारम्भ | puberty / adolescence / प्यूबर्टी | ADOLESCENCE. | ✓ |
| error | पीयूषिका | pituitary / pituitary gland / hypophysis | पिट्यूटरी. | ✓ |
| error | अवरक्त | infrared / infra red / infrared rays | हाइपोटेंशन. | ✗ |
| error | खुरपका मुंहपका | foot and mouth disease / foot and mouth / hoof and mouth disease | म्यूको-वेसीकल कैर्निया. | ✗ |
| error | अस्थिसुषिरता | osteoporosis / ऑस्टियोपोरोसिस / ओस्टियोपोरोसिस | OSTEOPOROSIS. | ✓ |
| error | वाष्पदावी | autoclave / autoclaving / ऑटोक्लेव | स्टीम बाथ. | ✗ |
| error | आंत्रेतर | parenteral / parenteral nutrition / पैरेंटरल | COLOSTOMY. | ✗ |
| error | विषाणु | virus / viruses / viral | वायरस. | ✓ |
| error | जीवाणु | bacteria / bacterium / bacterial | BACILLUS. | ✗ |
| error | प्रतिरक्षी | antibody / antibodies / immunoglobulin | VACCINATOR. | ✗ |
| error | प्रतिजन | antigen / antigens / एंटीजन | ANTIGEN. | ✓ |
| error | ओष्ठविदरण | cheilosis / cheilitis / angular cheilitis | CHEEK BITING. | ✗ |
| error | प्रदाह | inflammation / inflammatory / इन्फ्लेमेशन | INFLAMMATION. | ✓ |
| error | प्रतिजैविक | antibiotic / antibiotics / एंटीबायोटिक | ANTISEPTIC. | ✗ |
| error | प्रतिस्कंदी | anticoagulant / anticoagulants / blood thinner | ANTISCORBUTIC. | ✗ |
| error | निकट दृष्टि दोष | myopia / nearsightedness / near sightedness | MYOPIA. | ✓ |
| error | अरक्तता | anaemia / anemia / एनीमिया | रक्तता. | ✗ |
| error | ऊष्मायन | incubation / incubation period / इन्क्यूबेशन | INCUBATION. | ✓ |
| error | सूखा रोग | rickets / रिकेट्स | ख़ूक्कोपैथी. | ✗ |
| error | अन्नप्रणाली | oesophagus / esophagus / gullet | GASTRIC TUBE. | ✗ |
| error | पट्टिकाणु | platelet / platelets / thrombocyte | CORPUSCLE. | ✗ |
| error | गेहूं के बीज का तेल | wheat germ oil / wheatgerm oil | TRITICUM VULGARE. | ✗ |
| comparison | अस्थिभंग | fracture / fractures / bone fracture | FRACTURE. | ✓ |
| comparison | स्कंदन | coagulation / clotting / blood clotting | COAGULATION. | ✓ |
| comparison | अस्थिमृदुता | osteomalacia / ऑस्टियोमलेशिया | OSTEOPOROSIS. | ✗ |
| comparison | अवटु | thyroid / thyroid gland / थायरॉइड | ILEX. | ✗ |
| comparison | पित्ताशय | gallbladder / gall bladder / गॉलब्लैडर | गैल ब्लैडर. | ✗ |
| comparison | निषेचन | fertilization / fertilisation / फर्टिलाइजेशन | फेरिलाइजेशन. | ✗ |
| comparison | यक्ष्मा | tuberculosis / tb / phthisis | TUBERCLE. | ✗ |
| comparison | श्रोणि | pelvis / pelvic / पेल्विस | PELVIC. | ✓ |
| comparison | मनोभ्रंश | dementia / डिमेंशिया | DEMENTIA. | ✓ |
| comparison | रक्तस्राव | haemorrhage / hemorrhage / bleeding | रक्तस्राव. | ✗ |
| comparison | संगरोध | quarantine / क्वारंटाइन / क्वारंटीन | IMPRISONMENT. | ✗ |
| comparison | अपतानिका | tetany / टेटनी | ओवेरियन सिस्ट. | ✗ |
| comparison | पराबैंगनी | ultraviolet / ultra violet / uv | रेडियम ब्रोमाइड. | ✗ |
| comparison | अग्न्याशय | pancreas / पैंक्रियास | pancreas. | ✓ |
| comparison | उत्परिवर्ती | mutant / mutants / mutation | म्यूटेंट. | ✓ |
| comparison | बंध्यता | infertility / sterility / इनफर्टिलिटी | STENOSIS. | ✗ |
| comparison | कुष्ठ | leprosy / hansen's disease / hansen disease | LEPROSY. | ✓ |
| comparison | मज्जा | marrow / bone marrow / medulla | मेटर. | ✗ |
| comparison | अतिक्षुधा | hyperphagia / polyphagia / bulimia | पॉलीडिस्पेसिया. | ✗ |
| comparison | पर्युदर्याशोथ | peritonitis / पेरिटोनाइटिस | पेरिटोनाइटिस. | ✓ |
| comparison | रोधगलन | infarction / myocardial infarction / infarct | inflammation. | ✗ |
| comparison | ग्रसनी | pharynx / pharyngeal / throat | PHARYNX. | ✓ |
| comparison | संलक्षण | syndrome / सिंड्रोम | symptom. | ✗ |
| comparison | मेरुदण्ड | spinal cord / spine / spinal column | स्पाइनल कॉर्ड. | ✓ |
