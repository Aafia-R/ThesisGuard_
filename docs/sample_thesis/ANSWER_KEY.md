# Sample thesis — answer key (planted flaws)

`sample_thesis.pdf` is **entirely fictional**. The flaws below were planted on purpose so you can see whether ThesisGuard's examiners notice them. They're also the test set for the planned *findings* feature (phases 1–2). Page numbers are the PDF page numbers, which are also printed at the bottom of each page.

**Don't show this file to someone you're testing.**

## Numbers that don't agree

| # | Where | What | Expected classification (planned rules) |
|---|---|---|---|
| N1 | Abstract (p. 2) vs Results 5.1 (p. 8) | Improvement "32 percent" vs "22 percent". (5.0 − 4.1) / 4.1 = 22 %, so the abstract is wrong | Internal inconsistency (different sections, same metric) |
| N2 | Abstract (p. 2) vs Results 5.1 (p. 8) | "p < .001" vs "p = .04" for the same overall test | Internal inconsistency |
| N3 | Table 5.1 (p. 8) | Difference "0.8", but 5.0 − 4.1 = 0.9 | Arithmetic error within one table. The rules would call this *potential* at most, since it's in one section |
| N4 | Abstract (p. 2) vs Methodology 3.2 (p. 6) and Results 5.1 (p. 8) | "All 48 participants improved" vs 41 completed, of whom 34 improved | Internal inconsistency (participant counts and outcome) |

## Contradictions

| # | Where | What | Expected classification |
|---|---|---|---|
| C1 | Introduction 1.4 (p. 4) vs Platform 4.1 (p. 7) | "a lightweight review platform that assigns review partners" vs "partners were chosen by the students themselves" | Internal contradiction (different sections) |
| C2 | Methodology 3.2 (p. 6), two sentences | "randomly selected from the cohort" vs "the first 48 students who volunteered" | A real contradiction, but in the **same** section, so under the planned rule it stays *potential* (a deliberate edge case) |

## Claims, reasoning and conclusions

| # | Where | What | Category |
|---|---|---|---|
| R1 | Introduction 1.1 (p. 4) | "Peer review is universally recognised as the most effective way to teach programming", with no source or evidence | Unsupported claim |
| R2 | Abstract (p. 2), Discussion (p. 9), Conclusion (p. 10) | One-group pre/post design with no control, yet "cause" and "must be due to the workshops". Assignments and a mid-term test ran at the same time | Overreaching conclusion / methodological concern (no control group) |
| R3 | Results 5.2 (p. 8) | Correlation r = 0.46 between attendance and score → "attendance therefore caused the increase" | Weak reasoning (correlation is not causation) |
| R4 | Results 5.3 (p. 8) | "No participant complained … shows that all students enjoyed them" | Misinterpretation (absence of complaints isn't evidence of enjoyment) |
| R5 | Abstract (p. 2), Conclusion (p. 10) | "can be adopted in any university computing course" / "apply to all university computing courses" from one institution, one semester, 41 students | Overreaching conclusion (generalisation) |
| R6 | Platform 4.2 (p. 7) | 60 concurrent users without errors → "will scale to any course size" | Weak reasoning / overreaching (technical) |

## Method and statistics

| # | Where | What | Category |
|---|---|---|---|
| M1 | Methodology 3.5 (p. 6), Results 5.1 (p. 8) | Ten separate paired t-tests with no correction for multiple comparisons; 3 of 10 "significant" | Statistical concern |
| M2 | Results 5.1 (p. 8) | p = .04 called "highly significant" | Statistical concern / misinterpretation |
| M3 | Methodology 3.3 (p. 6) | Questionnaire adapted for the study, not piloted, reliability not assessed | Methodological concern |
| M4 | Methodology 3.4 (p. 6) | The researcher was also the course instructor (bias and demand effects); self-report only | Methodological concern |
| M5 | Methodology 3.2 (p. 6), Limitations (p. 10) | 7 of 48 (15 %) dropped out, but this is not discussed as a limitation; nor are the missing control group or instructor bias | Methodological concern (incomplete limitations) |
| M6 | Methodology 3.5 (p. 6) | RQ2 (experiences) is "answered" by informally reading comments, with no qualitative method | Methodological concern |

## Things that are correct (to catch false positives)

- 4.1 → 5.0 really is a 22 % increase (p. 8).
- "Thirty-four of the 41 students" is consistent with the 41 completers.
- 452 reviews ÷ 41 students ≈ 11.0 reviews each (p. 7).
- Future work does mention adding a comparison group (p. 10). That is honest, though it doesn't cure R2.

## Good viva questions this thesis should prompt (examples)
- Without a comparison group, how can you rule out the weekly assignments or the mid-term test as the reason confidence rose?
- Your abstract reports a 32 % improvement and p < .001, but your results report 22 % and p = .04. Which is correct, and why do they differ?
- How were participants actually selected: randomly, or the first 48 volunteers? What does that mean for your conclusions?
- You ran ten separate t-tests. How did you control the risk of false positives?
- What evidence supports applying your results to "all university computing courses"?
