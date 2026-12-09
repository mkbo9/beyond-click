# AI interactions

## Summary
This project was built with an LLM assistant. The developer did the conceptual planning and the big-picture decisions, ran every command and approved every public file. The assistant wrote most of the code and the first drafts, audited plans and ran simulations. This file records, for both phases, the prompts and suggestions that changed the analysis, what was accepted, changed or rejected and why, where the AI failed, and what we would do again.

Five turning points:
1. **Question reframed:** from "features that are inevitable in successful videos" to "what appears more often in a channel's top thumbnails than in its bottom ones", tested on channels the model never saw.
2. **An AI stress test found a silent bug** before any real data was used.
3. **The developer rejected a manual labelling step** that a speed-first AI plan had created. This led to an automatic labeller and to elements proposed by the pipeline itself.
4. **An AI delete step lost hand-made labels.** This led to strict file-safety rules.
5. **The developer caught a flawed explanation design.** The method was then validated with a planted test before any result was used.

Main lesson: the AI made the work much faster. Trust came only from checks it had to pass: shuffled labels, unseen channels, blind pages, planted tests.

**Contents:** [1. How AI was used](#1-how-ai-was-used) · [2. Phase I record](#2-phase-i-record-how-the-model-behaves) · [3. Phase II record](#3-phase-ii-record-what-the-model-learned) · [4. Working with the AI](#4-working-with-the-ai) · [5. Failure patterns](#5-failure-patterns) · [6. Best practices](#6-best-practices)

Names, channel handles, titles, dates and local paths are left out on purpose. Channels are called ch01…ch37. Result numbers come from [`results/run-v1/RESULTS.md`](../results/run-v1/RESULTS.md).

## 1. How AI was used
- **Who did what.**
  - **The developer:** planned the concept and decided how the parts fit together, what to test and what to publish. The developer also proposed bold, creative ideas; the AI assessed which were worth trying, and they decided together.
  - **The AI:** wrote most of the code and first drafts, audited plans, ran simulations, and explained the implementation where it was unclear.
- **Control.** The developer ran every command on a local laptop, checked outputs and check pages, and approved every file before it went public.
- **Chats.** One AI project holds several chats:
  - **A planning chat** managed the information: decisions, progress, rules, and the start prompt of the next chat.
  - **Short work chats** built one pipeline step each (see the [overview picture](../docs/images/overview.png), steps M1–M7). Each ended with a written handover.
- **Memory.** Project documents are the shared memory: plan, decision log, file contracts, rules, checklists. Handovers and old start prompts are archived word for word.
- **Assistant vs models in the pipeline.** The LLM assistant is separate from the models the project studies or uses (CLIP for image fingerprints, SmolVLM2 for element labels and group names). Their outputs need checks too.
- **Not done yet.** An agent setup that runs code on its own was planned but not set up, because of time. It is planned for later.

## 2. Phase I record: how the model behaves
Each line: prompt or suggestion (who) → response → decision.

### Plan, audit and data
- **Goal "features that are inevitable in successful videos"** (developer) → the AI pointed out that this claims cause, and that a set of successful videos has nothing to compare with → **accepted:** compare each channel's top 20% with its bottom 20%. A video's views are measured against the channel's usual views. Association wording only became a project rule.
- **Scope** (AI proposal; the developer set the time and compute limits) → thumbnails only: one per video, view counts from the official API, no video downloads. Frames and audio were moved to later.
- **"The pipeline only describes the data"** (an expert's critique) → **added:** a prediction test on channels the model never saw, each model next to a check on shuffled labels.
- **"Stress-test the plan before any real data"** (AI proposal, accepted) → the AI's simulations found 6 hidden problems:
  - Image fingerprints were matched to videos by row order: a reordered table dropped the test score from 0.63 to 0.37 with no error.
  - The planned "95%" error bars covered only 73–89% with few channels.
  - **Fixed:** every file is linked by video id; a t-interval over channels; fake runs kept separate from real data.
- **The repository was made public** (developer) → **rules:** real channel names stay in one local file; public texts use ch01…

### Image model and labeller
- **The AI's speed-first plan postponed the vision-language labeller**, against the developer's wish → the image-model elements then needed 200 yes/no cells labelled by hand → the developer: "a manual labelling step is a poor pipeline step" → **redesign:** an automatic labeller; hand labels only measure its accuracy. At the developer's request the AI had pre-filled those labels; the developer checked them one by one, and this is disclosed.
- **"Elements must not be a hand-picked list"** (developer) → the pipeline proposed candidates from three sources:
  - a scan of text phrases;
  - the model's own direction;
  - descriptions of the most top-like and most bottom-like thumbnails.

  **Decided together:** about 15 elements, because every extra element makes the multiple-testing correction stricter.
- **Labeller wording** (AI test) → strict questions with "…counts as no" made the labeller answer "no" to almost everything; short plain questions worked → wording mattered more than the method.
- **"Why do the scores look odd?"** (developer, looking at a check page) → the AI found a rounding bug: half precision made the scores jump in steps of 0.125 → **fixed** with a one-line change; accuracy unchanged.
- **Automatic group names** (from the labeller model) looked plausible but were wrong (PC cases named "retro-styled design", echoes of the prompt) → **replaced:** display names written from the blind check page, approved by the developer.

### Analysis and visualization
- **The first check pages showed top/bottom colours**, so checks could be steered by results (AI audit) → **blind check pages**; all settings fixed before the comparison.
- **The AI claimed an element-only model "found something"**, but that model had no shuffled check of its own → **claim withdrawn**; every model now gets one.
- **"Test the tool on 100 thumbnails"** (developer) → the AI: that would be in-sample; it used scores from models that never saw the channel instead → **published** as a reliability chart: among the most top-like tenth 62% are really top, among the most bottom-like tenth 34%.

### Channel search and the submitted run
- **"How do we make it proven?"** (developer) → more channels, chosen outcome-blind. The rules were fixed before running and no view counts were used. The AI proposed candidates through web search and wrote the screening helper; the developer checked each channel's niche by hand. 110 names → 24 new channels, plus 13 from development = 37.
- **Freeze** → the developer chose no version tag: the settings were published as a public commit before collection.
- **The AI's delete step emptied whole data folders** without checking which inputs lived inside → the 40 hand-checked labels were lost → the developer asked for **strict rules:** verified backup, exact paths and approval per path before any delete. No effect on results (the labels fed a report only), but no labeller accuracy on the final data.
- **A frozen rule hid most groups:** a 5% minimum share with 23 groups was never tested at the new scale → **disclosed fix:** 2% by a scale rule (the same ~50-thumbnail minimum). Both results are reported; the new-channel view ran only after the fix.
- **"Bring the 'not proven' rows below 50% via the settings"** (developer) → the AI declined: loosening thresholds after the results creates false findings → **instead:** bounds for each row, the spread per channel, and model-behaviour slices.
- **"Are the development channels a bias?"** (developer) → partly → public claims rest on the 24 new channels alone.
- **Time estimate** 15–25 min, real 3.2 h, with no progress output → **rule:** long steps print progress, and estimates come from a measured sample.
- **Outcome:**
  - Two products side by side (+8.7 points) and colourful thumbnails (+6.8) appear more often among top thumbnails, on the new channels too.
  - The model separates top from bottom weakly: AUC 0.596 (0.593 on new channels).
  - **Handed on to Phase II:** the comparison slice, the Apple group (lowest model score, 0.38, but measured on only 4 channels) and the groups with the most confident errors.

## 3. Phase II record: what the model learned
### Representation map and concept directions
- **Map** (AI): raw fingerprints group by channel (43% of nearest neighbours from the same channel; chance 3%) → **each channel's average look removed** → afterwards, top- and bottom-leaning areas appear (63% of thumbnails sit in one, 36% with shuffled labels). They mostly follow product type.
- **Concept directions** (AI): no text phrase lines up with the model's "top" direction beyond chance. The chart was hard to read for the developer → **kept local**, described in words only.

### Look-alikes (k-nearest neighbours)
- **The share of top among each thumbnail's 10 most similar thumbnails from other channels** beats the model (AUC 0.637 vs 0.596) and agrees with it only partly (rank correlation 0.37) → **reading:** the signal is many small similarities, not one rule.

### Occlusion and thumbnail tests
- **First occlusion design** (AI) → the developer: "the square is unreasonably big; prove the test makes sense before you use it" → the AI admitted three flaws:
  - it greyed the black padding bars;
  - its sanity check compared averaged maps, which is unfair to the real model;
  - its figure was misleading.

  → **dropped**, not reported. New rule: a test is validated before its result is used.
- **Planted test** (AI proposal) → paste a red square, train a small model to spot it, check that the map points at it.
  - At first it was not clear how to set a pass level, so the AI made an educated guess (70%) → the developer questioned it → square size (about 36 × 36 px) and levels "hint" (55%) / "reliable" (70%) were adjusted step by step together.
  - Result: 57 of 100 (random guess: 11; smaller squares: 41) → maps are a **hint**, not proof. Both results are published.
- **The AI noticed that its "deletion steps" pass by construction** at the first step → they are reported as a description, not as a check.
- **Result:** occlusion ran on confident-right and confident-wrong examples. Covering the 5 most important squares moves the score 42 points, 5 random squares 6 points. There is no common spot.
- **Thumbnail checks** (AI) found that thumbnails are padded, not cropped: black bars fill 44% of the model's input. "Why test the middle videos?" (developer) → an extra check on ordinary videos found at most a very weak link, not clear on the new channels → not part of the findings; kept local.
- **Publishing** (developer: "why do you mix percentages and decimals?") → one number convention, plus a findings / meaning / improvements structure. The AI also found its own duplicated text across the docs → each fact in one place.

## 4. Working with the AI
- **Where the developer's intervention mattered:**
  - rejecting the manual labelling step;
  - demanding that the pipeline propose its own elements;
  - the question that exposed the rounding bug;
  - catching the flawed occlusion design and questioning a guessed threshold;
  - privacy and file-safety rules;
  - refusing to treat the development channels as unbiased.
- **Least helpful:**
  - time estimates;
  - destructive file steps;
  - designing explanation methods;
  - confident claims without a check of their own;
  - plausible but wrong output from models in the pipeline.
- **Most helpful:**
  - writing code and tests fast;
  - audits and simulations of its own plans;
  - reproducible re-checks;
  - outcome-blind channel screening;
  - explaining statistics and tools on demand.
- **How the way of working changed:** one long chat (lost context) → a planning chat plus short work chats with documents as memory → explicit rules (backups, exact paths, approval per path, nothing published without an "ok") → validate a test before using its result.
- **With vs without AI (developer's view):**
  - *Speed:* code, tests and drafts came in minutes. Checking and fixing AI output still took real time.
  - *Complexity:* adding methods was easy, so breadth grew fast. The limit became understanding, not writing code.
  - *Convenience:* answers came on demand, but a plausible answer is easy to accept unchecked.
  - *Testing:* tests are cheap to write with AI, but a test is only as good as its design. Tests had to be validated too.
  - *Understanding:* the AI wrote most of the module code. The developer read the code, asked for explanations and used separate question-and-answer chats for the statistics and the architecture. The hardest part was judging whether a correct-looking method was the right one.
  - *Scope:* AI made a broader project possible in the time available: a self-built dataset, 37 channels, three Phase II methods with a validated check. Without AI the same questions could be studied with fewer methods and less time for checks.

## 5. Failure patterns
Each item: what happened → example from this project.
1. **A flawed explanation design that looks reasonable** → the first occlusion test greyed the padding bars and compared blurred averages.
2. **A claim without its own control** → "the element-only model found something", with no shuffled check behind it.
3. **A speed-first plan moves work onto the person** → postponing the labeller created 200 manual label cells.
4. **A destructive step built on a folder-level instruction** → a whole-folder delete lost hand-made labels; a data copy was moved outside the project without asking.
5. **Number details hidden in model defaults** → half precision rounded the labeller's scores to steps of 0.125.
6. **Guessed thresholds treated as rules** → the first 70% pass level for the planted test was an educated guess, not derived from anything.
7. **Plausible but wrong output from a model in the pipeline** → group names that sounded right and described the wrong thumbnails.
8. **Time estimates scaled linearly** → 15–25 min estimated, 3.2 h real, no progress output.
9. **Context loss and drift** → a long chat became unreliable; documents repeated or contradicted each other until a redundancy check; pasted names were kept without saying so.

## 6. Best practices
Each item: the practice → example from this project.
1. **Give every model its own shuffled-label check** → AUC 0.596 against 0.500 shuffled; a claim without this check was withdrawn.
2. **Validate an explanation method on a planted answer first** → the red-square test set occlusion to "hint" level.
3. **Publish settings before the final run; disclose any change** → the 5% → 2% fix is reported next to the published setting.
4. **Hide the outcome while checking** → blind check pages; channels chosen without view counts; claims rest on channels never used in development.
5. **Ask the AI to stress-test its own plan** → simulations found the row-order bug and the too-narrow error bars before any real data.
6. **Fake data first** → the whole pipeline ran on generated data before real data was collected.
7. **The person runs every command and approves every public file** → the files to publish are listed by name; a scan before each push; a fresh-clone test.
8. **File safety: verified backup, exact paths, approval per path** → no loss after the rule was introduced.
9. **One decision log, written handovers, documents as memory** → short chats stayed consistent; every decision can be traced.
