# AI interactions

This project was built with an AI assistant. This folder records how: the important prompts, what the AI suggested, what was accepted, changed or rejected and why, and what came out of it. Names, account handles, dates, local paths, video titles and thumbnails are left out on purpose.

## How the records are organised
| Path | Content |
|---|---|
| `phase1/` | pipeline M1–M7, first run, labeller redesign: one file per stage |
| `phase2/` | full run and the analysis of what the model learned (added later) |
| `failure_patterns.md` | where AI help went wrong, and how it was caught |
| `best_practices.md` | working rules that came out of these failures |

## Entry format
Every entry follows the same five steps:

```
### <short title>
- **Context:** what was being built or decided
- **Prompt (content):** what the developer asked, in short
- **AI suggestion:** what the AI proposed
- **Decision:** accepted / changed / rejected, and why
- **Outcome:** what happened as a result (code, numbers, a later correction)
```

## Index
| Stage | File |
|---|---|
| Project plan and design | [phase1/01_plan_and_design.md](phase1/01_plan_and_design.md) |
| M1–M2: collect and label | [phase1/02_collect_and_label.md](phase1/02_collect_and_label.md) |
| M3–M4: fingerprints, groups, elements | [phase1/03_group_and_describe.md](phase1/03_group_and_describe.md) |
| M5–M6: comparison and model | [phase1/04_compare_and_predict.md](phase1/04_compare_and_predict.md) |
| M7: visualisation | [phase1/05_show.md](phase1/05_show.md) |
| First run and freeze | [phase1/06_first_run.md](phase1/06_first_run.md) |
| Labeller redesign | [phase1/07_labeller_redesign.md](phase1/07_labeller_redesign.md) |
| Phase 2 | [phase2/README.md](phase2/README.md) |
