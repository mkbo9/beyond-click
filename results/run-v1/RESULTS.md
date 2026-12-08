# Results: run v1

Back to the [README](../../README.md) · how it works: [OVERVIEW.md](../../docs/OVERVIEW.md)

37 channels of consumer tech reviews, 6,656 thumbnails; a channel's top 20% (1,339 thumbnails) compared with its bottom 20% (1,339). Association only: "appears more often in top thumbnails", never "causes".

## Main findings
- **Two products side by side** (+8.8 points) and **colourful thumbnails** (+6.8) appear more often among a channel's top videos; both hold on the 24 channels never used during development.
- **Faces, big text, a product in hand, smiling:** no consistent difference between top and bottom thumbnails.
- **Visual groups** mostly follow the product type (laptops, home gadgets, lifestyle scenes), so group differences are partly topic, not design.
- **The model** that sees only the thumbnail tells a channel's top from its bottom videos better than chance on channels it never saw, but weakly: AUC 0.596 (coin flip 0.5; new channels 0.593).
- **What it relies on:** many small cues, not one rule. Look-alikes from other channels predict better than the model (0.637), and each thumbnail's score depends on its own small region of the picture, with no common spot.

## Settings
All settings were published before the final run (commit `a90101e`), except the minimum share (5% → 2%), lowered after the first results to keep the same ~50-thumbnail minimum on the larger dataset; results under both values are reported. "Confirmed" = holds on the 24 new channels alone. Details of both: [OVERVIEW.md, section 4](../../docs/OVERVIEW.md#4-run-v1-two-views-and-one-disclosed-change).

## What appears more often in top or bottom thumbnails
Share among top − share among bottom, in percentage points, averaged over channels; 95% bar over channels.

| Row | All 37 channels | 24 new channels | Published rule (5%) | Rule 2% |
|---|---|---|---|---|
| comparison: two products side by side | **+8.8** (+4.0, +13.5) | +8.4 (+2.1, +14.7) | confirmed, more in top | confirmed |
| colourfulness (measured) | **+6.8** (+1.7, +11.9) | +8.4 (+1.2, +15.6) | confirmed, more in top | confirmed |
| g17: laptop product shot, colourful screen | +6.3 (+2.2, +10.4) | +6.9 (+1.1, +12.6) | confirmed, more in top | confirmed |
| g1: PC case / device studio shot | −4.0 (−6.9, −1.2) | −4.6 (−8.1, −1.0) | confirmed, more in bottom | confirmed |
| g13: lifestyle and event scenes (mixed) | −5.7 (−8.3, −3.1) | −5.4 (−8.8, −2.0) | confirmed, more in bottom | confirmed |
| g21: excited presenter + phone screens | +3.1 (+0.1, +6.1) | +3.5 (+0.1, +6.9) | not tested | confirmed after the share fix |
| g15: home gadgets (robot vacuums etc.) | −4.1 (−7.4, −0.8) | −5.4 (−10.1, −0.7) | not tested | confirmed after the share fix |
| outdoor scene | −2.5 (−4.9, −0.1) | −1.6 (−5.0, +1.7) | more in bottom, not confirmed | not confirmed |

- The two elements are the style-level evidence. Groups g1, g13, g15, g17 partly reflect the product type (topic), not only the design. g15 and g21 became testable only with the 2% rule, which was set after the first results, so they are weaker evidence.
- **No consistent difference** (all 37 channels, 95% bar): face +3.0 (−1.4, +7.5) · big text +1.2 (−3.5, +5.8) · product in hand +1.8 (−5.3, +9.0) · smiling −2.2 (−6.8, +2.4) · several products +0.6 (−3.8, +5.0) · question text −0.8 (−3.5, +1.9). Any real difference is likely smaller than the upper end of these bars, and channels disagree.

![Top vs bottom, both rules](figures/top_vs_bottom.png)

## Model on channels it never saw
AUC per channel, averaged (0.5 = coin flip); each model with its own check on labels shuffled within channels, 1,000 times.

| Model | All 37 channels | Shuffled check (95% range) | 24 new channels |
|---|---|---|---|
| fingerprint model (channel-centred CLIP) | **0.596** | 0.500 (0.470–0.529), p = 0.001 | 0.593 (0.549–0.637), above 0.5 in 20 of 24 |
| element-only, 12 elements (published rule) | 0.576 | 0.499, p = 0.001 | 0.567, 18 of 24 |
| element-only, 15 elements (2% rule) | 0.572 | 0.500 (0.470–0.530), p = 0.001 | 0.562, 17 of 24 |
| fingerprint model, raw (not centred) | 0.577 | 0.500, p = 0.001 | 0.576, 18 of 24 |

The signal is real but weak: the model ranks a channel's top thumbnail above a bottom one about 60% of the time.

![Model vs its shuffled check](figures/model_vs_shuffled.png)

## How the model behaves (Phase I)
Every thumbnail was scored by a model that never saw its channel. Among the 10% of each channel's thumbnails the model finds most top-like, 62% are really top; among the 10% it finds most bottom-like, 34% (no signal: 50%). It gives higher scores to the cues the comparison found (two products side by side: mean score 0.570 vs 0.475 without), and it fails inside some product-type groups (Apple products: AUC 0.38, below chance).

![How often the model is right](figures/model_right_by_confidence.png)

## What the model learned (Phase II)
The map and the look-alikes work on the model's own input (channel-centred CLIP fingerprints); occlusion changes the image itself.

- *Representation map:* raw thumbnails group by channel (43% of a thumbnail's 10 nearest neighbors come from its own channel; chance 3%); after removing each channel's average look still 29%. After centering, top and bottom thumbnails form top- or bottom-leaning areas more often than chance (63% of them sit in such an area; 36% with labels shuffled within channels, 95% range 30–43%). The top-leaning areas hold smartwatches, excited presenters with phone screens and one channel's news-show template; the bottom-leaning areas hold home gadgets, lifestyle scenes and handheld game consoles: mostly product type, in line with the group results.
- *Look-alikes from other channels (k-nearest neighbors):* for each thumbnail, the share of top among its 10 most similar thumbnails of other channels. This simple score separates top from bottom better than the model (AUC **0.637** vs 0.596; shuffled 0.501, p = 0.005; 0.640 on the new channels, above chance in 22 of 24) and agrees with it only partly (rank correlation 0.37). Looking like thumbnails that did well elsewhere goes with top; the signal is many small similarities, not one rule.
- *Occlusion: which part of a thumbnail moves its score?* We cover one part of the picture with a grey square (the picture is cut into 9 × 5 squares of about 36 × 36 px; the black bars around it are never covered) and measure how much the model's score changes. The score runs from 0 to 100.
  - *Can the method be trusted?* We pasted a red square into thumbnails and trained a small model of the same type to spot it. Occlusion pointed at the red square in 57 of 100 thumbnails (a random guess: 11 of 100; with smaller squares: 41 of 100). So one map is a useful hint, not proof.
  - *Result (804 thumbnails):* covering the 5 most important squares moves the score by 42 points on average; covering 5 random squares by 6 points. "Moves" = away from what the model decided, towards the other side (e.g. a top-like score of 90 falls to about 48). Each thumbnail's score depends on a small part of the picture.
  - That part is different in every thumbnail: there is no common spot (the middle of the picture holds about the share it would hold by chance).
  - The maps come from what the model learned: a model trained on shuffled labels gives unrelated maps.

| Technique | What it says | Two products side by side | Apple products (model below chance) |
|---|---|---|---|
| Model behaviour (Phase I) | scores the cues the comparison found higher | mean score 0.570 vs 0.475; AUC inside 0.55 | AUC 0.38 |
| Representation map | the channel's own look is the strongest structure | – | – |
| Look-alikes (kNN) | similarity to other channels' top thumbnails | AUC inside 0.62 | AUC 0.49 (about chance) |
| Occlusion | each score depends on a small part of the picture; no common spot | covering one square moves the score by 6 points on average (other thumbnails: 3–4) | 6 points |
| Concept directions (model weights vs text phrases) | tried; no single phrase beyond its shuffled band (kept local) | – | – |

![Occlusion: greying the key squares vs random squares](figures/occlusion_steps.png)

![Look-alikes vs the model](figures/lookalikes_vs_model.png)

## What it means
- **For thumbnails in this niche:** showing two products side by side and using strong colors go together with a channel's better-performing videos, across many channels. This is an association: comparison videos may also differ in topic and title, so the design cannot be separated from what the video is about.
- **Popular advice is not universal:** faces, big text and a product in hand do not appear more often in top thumbnails across these channels; if they help, the effect is small or differs from channel to channel.
- **Every channel must be compared with itself:** in the raw fingerprints a channel's own look is the strongest pattern; only after removing it do top and bottom thumbnails separate at all.
- **The thumbnail carries a real but small signal:** the model ranks a top thumbnail above a bottom one of the same channel about 60% of the time. It is not a tool to predict how a single video will do.
- **There is no single winning element:** the signal is spread over many small cues (look-alikes beat the model; occlusion finds a different key region in every thumbnail).

## Limitations
- Association only, never cause; topic, title and upload timing also affect views.
- Visual groups mostly follow product type, and some groups are one channel's style, so a group difference may be the topic, not the design.
- One niche; with 37 channels only differences of roughly 4–7 percentage points can be shown.
- The element labeller makes mistakes: it misses many small faces (30% of thumbnails marked "face", about half really show one), so face differences are underestimated. Its accuracy was measured for 3 elements on 40 thumbnails of the first run, checked by hand; the label file was lost before run v1, so there is no accuracy figure on run v1 thumbnails.
- HDBSCAN left most thumbnails ungrouped, so the pre-set KMeans fallback made the groups (k = 23); some groups are mixed or mostly one channel's template.
- The slice numbers (AUC and mean p_top per element or group) describe the model; small slices are noisy.
- The model score (p_top) ranks thumbnails within a channel; it is not a calibrated probability.
- Thumbnails can change after upload; the pipeline sees the current one.
- The 24 new channels come from the same collection as the others: the new-channel view is blind to the development of the pipeline, but it is not an independent collection.
- The 13 earlier channels were checked against the channel rules for the report only; they were kept because their earlier results had already been seen.
- **Limited data:** 37 channels and 2,678 compared thumbnails. An extra check on the middle videos (neither top nor bottom; the model never used them) found that the model's score lines up with their views only very weakly (correlation 0.06, where 0 = no link and 1 = perfect), and not clearly on the 24 new channels alone; with this amount of data such a weak link can be neither confirmed nor ruled out.
- Occlusion maps are a hint: the method found a pasted red square in 57 of 100 thumbnails. The square size was chosen in that test, which uses no top/bottom information.

## Improvements to perform better (not tested)
1. **More channels and other niches:** narrower bars, and a test of whether the patterns are specific to tech reviews.
2. **Separate topic from design:** read the product type from the titles and compare thumbnails only within the same product type.
3. **Better element detection:** a face detector with face size (faces are under-counted now), text reading (OCR) for big text and question text, and the labeller's accuracy measured on run v1 thumbnails.
4. **Better input for the model:** use the whole 16:9 picture without black bars (they fill 44% of the model's input now) and try a larger CLIP model.
5. **Better model, tested fairly:** tune the model setting and try a non-linear model with nested cross-validation (tuning only on training channels); combine the model with the look-alike score, which beat it.
6. **Explanations on objects, not squares:** cover whole faces, text blocks or products (found by a segmentation model) instead of grid squares.
7. **Cause, not only association:** only A/B tests of thumbnails on live videos can show whether a thumbnail change causes more views.

## Result files
Aggregated only: channels as ch01…, no thumbnails, titles, handles or per-video data. Effects in points (share among top − share among bottom, averaged over channels, 95% interval over channels); AUC per channel, averaged (0.5 = coin flip); every model score comes from a model that never saw the channel. Files next to this page: `figures/` (charts), `tables/` (numbers).

| Chart (`figures/`) | Table (`tables/`) | Question |
|---|---|---|
| `dataset_funnel.png` | `dataset_funnel.csv` | how the dataset was built (channel search, skipped videos, top / middle / bottom) |
| `top_vs_bottom.png` | `top_vs_bottom.csv` | which elements and groups appear more often in top or bottom thumbnails; published 5% rule next to the 2% rule; all channels and new channels; confirmed or not |
| `channel_spread.png` | `channel_spread.csv` | how much channels differ, for four key rows (one value per channel) |
| `model_vs_shuffled.png` | `models.csv`, `model_by_channel.csv` | does the model beat its own shuffled-label check, on all and on new channels? |
| `model_right_by_confidence.png` | `model_right_by_confidence.csv` | share really top in each tenth of the model's score inside the channel |
| `model_score_by_element.png` | `model_by_slice.csv` | the model's average score and AUC for thumbnails with and without each element, and per group |
| `map_raw_vs_centred.png` | `map_same_channel_neighbours.csv`, `map_areas.csv` | representation map: channel look in the raw fingerprints; top- and bottom-leaning areas after centring |
| `lookalikes_vs_model.png` | `lookalikes.csv`, `lookalikes_by_channel.csv` | do the 10 most similar thumbnails of other channels predict top? |
| `v7_map_points.png` | – | the same representation map with one dot per thumbnail (no images or ids) |
| – | `phase1_targets.csv` | the model and the look-alikes on the Phase I targets (comparison slice, Apple group, groups with the most confident errors) |
| `occlusion_planted.png` | `occlusion_planted.csv` | check of the method: does the occlusion map find a square pasted on purpose (two square sizes)? |
| `occlusion_steps.png` | `occlusion_deletion_steps.csv`, `occlusion_one_square.csv` | how many points the score moves when the 1–5 most important squares are covered, next to random squares |
| `synthetic_example.png` | `synthetic_example.csv` | one drawn picture (not a real thumbnail) through the model: score, nearest group, occlusion map |
| `occlusion_where.png` | `occlusion_where.csv`, `occlusion_maps.csv`, `occlusion_model_dependence.csv` | where in the picture the effect sits; agreement with maps of a model trained on shuffled labels |

Columns: `new` / `new_*` = the 24 new channels alone; `frozen_*` = published settings (5% minimum share); no prefix = 2% minimum share; `confirmed_*` = finding over all channels that keeps its direction with a 95% interval excluding 0 on the new channels.
