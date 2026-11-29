# 0002. Merge the Introduction and Background into one chapter

- **Status:** Accepted
- **Date:** 2026-11-29
- **Task:** none

## Context

The [original plan](../thesis-plan.md) and the README give the thesis a separate Introduction followed by "1. Background". The AGH template numbers the Introduction as a chapter, so in the PDF the Background became Chapter 2 and every later chapter was one number off from the README. This is a computer-science diploma project, where a single opening chapter that motivates the problem and then gives the necessary background is a common structure.

## Options

1. **Keep two chapters.** The research question sits in a short chapter of its own, but the numbering in the PDF disagrees with the README unless the Introduction is made unnumbered, which departs from the template.
2. **Merge them into Chapter 1.** The problem, goal, research question and contribution come first, then the background sections, then the research gap and the structure of the thesis. The numbering of Foundations, Experiment and Conclusions matches the README. The risk is a long first chapter that buries the goal.

## Decision

Option 2. The goal, research question and contribution stay in the first pages of Chapter 1, before any background section, which removes the main risk. The template's numbered Introduction is kept, and the remaining chapters keep the numbers the plan already uses.

## Consequences

- Chapter 1 is "Introduction": context, problem, goal and research question, contribution, approach, then the background sections (`thesis/background.tex`, input into `thesis/introduction.tex`), the research gap, and the structure of the thesis.
- Tasks 8.1 and 8.4 now write different parts of the same chapter: 8.1 the background sections, 8.4 the opening sections and the abstract. The README's Phase 8 table and thesis structure table are updated in the same PR.
- References to "Chapters 1 and 2" in Phase 1 (task 1.5 and its checkpoint) still hold: Chapter 1 contains the background.
