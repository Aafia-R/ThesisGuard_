"""
Builds docs/sample_thesis/sample_thesis.pdf: an ENTIRELY FICTIONAL thesis for
trying ThesisGuard by hand (upload, analysis, literature, questions, viva).

    .venv\\Scripts\\python.exe docs\\sample_thesis\\build_sample_thesis.py

Everything in it is invented: the author, institution, participants, data and
references. It deliberately contains flaws for the examiner (and the planned
findings feature) to detect; ANSWER_KEY.md lists them. Do not cite it.

Layout matches what ThesisGuard's structure detection expects: bold headings
(16 pt chapters, 13 pt sections), 11 pt body text, a running header, page
numbers and PDF bookmarks.
"""

from pathlib import Path

import pymupdf

OUT = Path(__file__).with_name("sample_thesis.pdf")
HEADER = "Peer Code Review and Programming Self-Efficacy (fictional sample thesis)"
LEFT, RIGHT, TOP, BOTTOM = 72, 523, 72, 770
BODY, H1, H2 = 11, 16, 13

# A page is a list of blocks: ("h1"|"h2"|"p"|"center"|"title"|"row"|"caption", content)
PAGES = [
    [("title", "Peer-Led Code Review Workshops and Programming Self-Efficacy"),
     ("title", "in First-Year Computing Students"),
     ("center", ""),
     ("center", "A fictional sample thesis for ThesisGuard testing"),
     ("center", ""),
     ("center", "Alex Morrow (fictional author)"),
     ("center", "Northbridge Institute of Technology (fictional institution)"),
     ("center", "Master of Science in Computing Education"),
     ("center", "2026"),
     ("center", ""),
     ("center", "Every person, institution, dataset and reference in this document is invented."),
     ("center", "It exists only to test ThesisGuard and must not be cited.")],

    [("h1", "Abstract"),
     ("p", "Many first-year computing students doubt their ability to program, and low programming "
           "self-efficacy is associated with dropping out of computing degrees. This thesis investigates "
           "whether a series of peer-led code review workshops improves the programming self-efficacy of "
           "first-year students."),
     ("p", "Forty-eight first-year students took part in six weekly workshops in which they reviewed each "
           "other's code using a structured checklist supported by a small web platform. Self-efficacy was "
           "measured with a ten-item questionnaire before and after the workshops."),
     ("p", "Mean self-efficacy rose from 4.1 to 5.0 on a seven-point scale, an improvement of 32 percent "
           "(p < .001). All 48 participants improved. The results show that peer code review workshops cause "
           "a substantial increase in programming self-efficacy, and the approach can be adopted in any "
           "university computing course.")],

    [("h1", "Contents"),
     ("p", "Abstract .......... 2"),
     ("p", "1 Introduction .......... 4"),
     ("p", "2 Literature Review .......... 5"),
     ("p", "3 Methodology .......... 6"),
     ("p", "4 The Review Platform .......... 7"),
     ("p", "5 Results .......... 8"),
     ("p", "6 Discussion .......... 9"),
     ("p", "7 Limitations .......... 10"),
     ("p", "8 Conclusion and Future Work .......... 10"),
     ("p", "References .......... 11")],

    [("h1", "1 Introduction"),
     ("h2", "1.1 Background"),
     ("p", "Introductory programming courses have high failure and withdrawal rates. Students who believe they "
           "cannot learn to program tend to avoid difficult exercises, ask for help less often and give up "
           "sooner. Self-efficacy, a person's belief in their ability to succeed at a specific task, is "
           "therefore a recurring concern in computing education."),
     ("p", "Peer review is universally recognised as the most effective way to teach programming."),
     ("h2", "1.2 Research Problem"),
     ("p", "First-year students at the institution receive feedback on their code mainly from automated tests "
           "and occasionally from teaching assistants. They rarely read code written by others, and they have "
           "few structured opportunities to discuss design decisions with peers."),
     ("h2", "1.3 Research Questions"),
     ("p", "RQ1: Do peer-led code review workshops increase the programming self-efficacy of first-year "
           "computing students?"),
     ("p", "RQ2: How do students experience giving and receiving code review from peers?"),
     ("h2", "1.4 Contributions"),
     ("p", "The thesis contributes a six-week workshop design, a lightweight review platform that assigns "
           "review partners, and an evaluation of the workshops with first-year students.")],

    [("h1", "2 Literature Review"),
     ("p", "Self-efficacy theory proposes that mastery experiences, vicarious experiences, verbal persuasion "
           "and emotional states shape a person's beliefs about their capabilities (Halloway, 2018). In "
           "programming, mastery experiences are often limited to passing automated tests."),
     ("p", "Code review is standard practice in professional software development. Brennick and Osei (2020) "
           "describe classroom review activities in which students annotate each other's programs, and report "
           "that students valued seeing alternative solutions."),
     ("p", "Varga (2021) compared review checklists with free-form comments and found that checklists helped "
           "novices focus on readability and correctness rather than style alone."),
     ("p", "Few studies have examined whether structured peer review changes how confident first-year students "
           "feel about programming. This gap motivates the present study.")],

    [("h1", "3 Methodology"),
     ("h2", "3.1 Research Design"),
     ("p", "The study used a one-group pre-test and post-test design. All participants took part in the "
           "workshops, and no comparison group was used because every student on the course was offered "
           "the workshops."),
     ("h2", "3.2 Participants"),
     ("p", "Participants were randomly selected from the first-year cohort of 210 students."),
     ("p", "Recruitment took place through an announcement on the course forum, and the first 48 students "
           "who volunteered were enrolled. Of these, 41 completed both questionnaires; seven left the study "
           "after the second workshop."),
     ("h2", "3.3 Instrument"),
     ("p", "Self-efficacy was measured with a ten-item questionnaire adapted for this study. Each item was "
           "rated on a seven-point scale from 1 (not at all confident) to 7 (completely confident). The "
           "questionnaire was not piloted, and its reliability was not assessed."),
     ("h2", "3.4 Procedure"),
     ("p", "The researcher, who was also the course instructor, ran six weekly ninety-minute workshops. In "
           "each workshop students submitted a short program, reviewed two programs written by other students "
           "using a structured checklist, and discussed the reviews in small groups."),
     ("h2", "3.5 Analysis"),
     ("p", "A paired t-test was run separately on each of the ten questionnaire items, and on the overall mean "
           "score. Open comments from the final questionnaire were read to identify common themes.")],

    [("h1", "4 The Review Platform"),
     ("p", "A small web platform supported the workshops. Students uploaded their program, received two "
           "programs to review and completed the checklist online."),
     ("h2", "4.1 Partner Assignment"),
     ("p", "Review partners were chosen by the students themselves at the start of each workshop, so that "
           "friends could work together."),
     ("p", "The platform stored each pairing so that a student never reviewed the same partner twice in a row."),
     ("h2", "4.2 Implementation"),
     ("p", "The platform was written in Python with a relational database. It handled up to 60 concurrent "
           "users in the workshops without errors, so it will scale to any course size."),
     ("h2", "4.3 Measured Usage"),
     ("p", "Across the six workshops the platform recorded 452 completed reviews. On average each student "
           "completed 11.0 reviews.")],

    [("h1", "5 Results"),
     ("h2", "5.1 Self-Efficacy"),
     ("p", "Table 5.1 summarises the overall self-efficacy scores of the 41 students who completed both "
           "questionnaires."),
     ("caption", "Table 5.1 Overall self-efficacy (seven-point scale, n = 41)"),
     ("row", ("Measure", "Pre-test", "Post-test", "Difference")),
     ("row", ("Mean", "4.1", "5.0", "0.8")),
     ("row", ("Standard deviation", "1.2", "1.1", "")),
     ("p", "The overall mean score rose from 4.1 to 5.0, an improvement of 22 percent. The paired t-test on "
           "the overall score gave p = .04, a highly significant result."),
     ("p", "Of the ten items, three showed a significant increase at p < .05; the other seven did not change "
           "significantly. Thirty-four of the 41 students reported a higher overall score after the workshops."),
     ("h2", "5.2 Attendance"),
     ("p", "Students who attended more workshops had higher post-test scores (r = 0.46). Attendance therefore "
           "caused the increase in self-efficacy."),
     ("h2", "5.3 Student Comments"),
     ("p", "No participant complained about the workshops in the final questionnaire, which shows that all "
           "students enjoyed them. Several students wrote that reading other people's code showed them "
           "different ways to solve the same problem.")],

    [("h1", "6 Discussion"),
     ("p", "The increase in self-efficacy is consistent with self-efficacy theory: reviewing peers' code offers "
           "vicarious experiences, and positive comments from peers act as verbal persuasion."),
     ("p", "Because the workshops were the only change during the six weeks, the improvement must be due to the "
           "workshops. Other parts of the course, such as the weekly assignments and the mid-term test, ran at "
           "the same time but are unlikely to have affected confidence."),
     ("p", "The finding that students valued seeing alternative solutions agrees with Brennick and Osei (2020).")],

    [("h1", "7 Limitations"),
     ("p", "The study took place at a single institution over one semester. Self-efficacy was measured with "
           "self-report questionnaires only."),
     ("h1", "8 Conclusion and Future Work"),
     ("p", "Peer-led code review workshops increased the programming self-efficacy of first-year computing "
           "students. The results apply to all university computing courses, and institutions should make such "
           "workshops compulsory."),
     ("p", "Future work could add a comparison group, follow students into their second year, and measure "
           "programming performance as well as confidence.")],

    [("h1", "References"),
     ("p", "All references below are fictional and exist only inside this sample thesis."),
     ("p", "Brennick, L. and Osei, K. (2020). Reading each other's code: review activities in introductory "
           "programming. Fictional Journal of Computing Education, 12(3), 45-61."),
     ("p", "Halloway, R. (2018). Belief and Ability in Learning to Program. Imaginary Academic Press."),
     ("p", "Varga, E. (2021). Checklists versus comments in novice code review. Proceedings of the Invented "
           "Conference on Computing Education, 88-95.")],
]

BOOKMARKS = [  # level, title, page (1-based)
    [1, "Abstract", 2], [1, "1 Introduction", 4], [1, "2 Literature Review", 5], [1, "3 Methodology", 6],
    [1, "4 The Review Platform", 7], [1, "5 Results", 8], [1, "6 Discussion", 9], [1, "7 Limitations", 10],
    [1, "8 Conclusion and Future Work", 10], [1, "References", 11],
]
COLUMNS = (72, 230, 320, 410)


def wrap(text: str, font: str, size: float, width: float) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if pymupdf.get_text_length(candidate, fontname=font, fontsize=size) <= width:
            line = candidate
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def build() -> bytes:
    document = pymupdf.open()
    for number, blocks in enumerate(PAGES, start=1):
        page = document.new_page(width=595, height=842)
        if number > 1:
            page.insert_text((LEFT, 40), HEADER, fontsize=8, fontname="helv")
            page.insert_text((290, 810), str(number), fontsize=9, fontname="helv")
        y = TOP + (150 if number == 1 else 0)
        for kind, content in blocks:
            if kind == "h1":
                y += 10
                page.insert_text((LEFT, y), content, fontsize=H1, fontname="hebo")
                y += H1 * 1.6
            elif kind == "h2":
                y += 6
                page.insert_text((LEFT, y), content, fontsize=H2, fontname="hebo")
                y += H2 * 1.5
            elif kind == "title":
                width = pymupdf.get_text_length(content, fontname="hebo", fontsize=18)
                page.insert_text(((595 - width) / 2, y), content, fontsize=18, fontname="hebo")
                y += 26
            elif kind == "center":
                width = pymupdf.get_text_length(content, fontname="helv", fontsize=12)
                page.insert_text(((595 - width) / 2, y), content, fontsize=12, fontname="helv")
                y += 20
            elif kind == "caption":
                page.insert_text((LEFT, y), content, fontsize=10, fontname="hebo")
                y += 16
            elif kind == "row":
                for x, cell in zip(COLUMNS, content):
                    page.insert_text((x, y), cell, fontsize=BODY, fontname="helv")
                y += 16.5
            else:  # paragraph
                for line in wrap(content, "helv", BODY, RIGHT - LEFT):
                    page.insert_text((LEFT, y), line, fontsize=BODY, fontname="helv")
                    y += BODY * 1.45
                y += 7
            if y > BOTTOM:
                raise ValueError(f"page {number} overflows; split its content")
    document.set_toc(BOOKMARKS)
    document.set_metadata({"title": "Peer-Led Code Review Workshops and Programming Self-Efficacy (fictional)",
                           "author": "Alex Morrow (fictional)", "subject": "ThesisGuard sample thesis"})
    data = document.tobytes(garbage=3, deflate=True)
    document.close()
    return data


if __name__ == "__main__":
    OUT.write_bytes(build())
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {len(PAGES)} pages)")
