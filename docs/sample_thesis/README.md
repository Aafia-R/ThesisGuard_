# Sample thesis for manual testing

| File | What it is |
|---|---|
| `sample_thesis.pdf` | An **entirely fictional** 11-page master's thesis: *Peer-Led Code Review Workshops and Programming Self-Efficacy in First-Year Computing Students* (author, institution, participants, data and references are all invented) |
| `ANSWER_KEY.md` | The flaws planted in it on purpose (numbers that don't agree, contradictions, unsupported claims, overreaching conclusions, method and statistics problems), plus the parts that are correct |
| `build_sample_thesis.py` | Rebuilds the PDF from the text in the script |

## Use it
1. Sign in to ThesisGuard (any test account) and upload `sample_thesis.pdf`.
2. **Process** it. ThesisGuard detects these sections:
   - Abstract, Contents;
   - chapters 1–8 with their subsections (for example 3.1–3.5 and 5.1–5.3);
   - References.

   This was checked offline with the real PDF processing and structure detection.
3. Then try analysis, literature search, questions and the viva, each as you normally would. These need AI enabled and your consent for any cloud provider. The thesis is fictional, so it's safe to use for testing.
4. Compare what the examiners ask with `ANSWER_KEY.md`.

## Rebuild it
```powershell
.\.venv\Scripts\python.exe docs\sample_thesis\build_sample_thesis.py
```
The layout uses bold 16 pt chapter headings, 13 pt section headings, 11 pt body text, a running header, page numbers and PDF bookmarks, which is what ThesisGuard's structure detection expects. If you edit the text and a page overflows, the script stops and names the page.

**Don't cite it:** nothing in it is real.
