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