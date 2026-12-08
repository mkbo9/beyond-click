# Human-only part

Content:
- a nearest-neighbour view of thumbnail fingerprints (code + figure)
- a short log: time spent, where it got stuck, what was looked up
- a comparison with the AI-assisted version of the same view
- a visualization of parts of the AI-model used in other parts of the project


# group_fit.py

This file contains functions that visualize the model CLIP that is used in other parts of the project. It *requires* true data, that means completing a run of the project to at least the end of m3. Resulting plots are always saved in ./human-only/results

The functions implemented are as follows:
- load_model_forvis()
- show_conv1_weights(model, x_by, y_by, verbose)
- show_visual_posembed_cosim(model, verbose)
- show_visual_residual_blocks(model, preprocess, device, video_id, block_ids, verbose)
- group_scatterplot(df, verbose)
- lowest_analysis(df, verbose)
- various helper functions

How to run:
`uv run ./human-only/group_fit.py`
or with additional arguments:
`uv run ./human-only/group_fit.py --video_id 1_7bguKufio --block_ids 1 2 3 4 --verbose false`
From the project root.

# knn_neighbours.py

This file contains functions that aim to compare the strength of the classifier head, to a regular k-Nearest-Neighbors algorithm (or Neighbours. american vs british english). It deals in datasets generated past m4_group, so make sure you have passed that part in your runs.

For each video thumbnail, it calculates the KNN score to neighbors that are not from the same channel, and that are labeled as 'top'. Based on that score, we can then calculate AUC and compare that to the model's predictions. The resulting datasets are saved to `root/outputs/run-runid/human-only` (some manual directory adding may be required), and the plots will be saved to ./human-only/results

How to run:
`uv run ./human-only/knn_neighbours.py`. Take care to use the british-english version. With additional arguments:
`uv run ./human-only/knn_neighbours.py --root ./.fake_run --k 5 --run fake --verbose`; That would be a run on fake data.

#### Results
KNN keeps up with the classification head quite nicely. It does at times lag behind in speed, but produces results that are comparable, and sometimes even better, than the model. Its weaknesses are highly specific thumbnails.