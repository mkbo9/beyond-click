## Reflections on the image model (CLIP) and the groups

These notes go with `group_fit.py`. The pictures are written to `outputs/run-<id>/contrib/`
(local only, some show real thumbnails). The kNN comparison is described in
`human-only/README.md`.

The project uses two parts: CLIP ViT-B/32 turns each thumbnail into 512 numbers (an embedding,
or fingerprint), and a classification head (logistic regression) on these fingerprints scores
whether a thumbnail belongs to a channel's top or bottom videos. Whilst the classification head
is simple, the architecture of CLIP is worth a closer look.

### CLIP architecture

Running `group_fit.py` with `--verbose` prints the full model. It has an image part (the
VisionTransformer) and a text part (a second Transformer with a token embedding); the project
uses the image part for the fingerprints. The image part starts with a 2d convolution layer that
cuts the image into a 7x7 grid of patches, followed by 12 residual attention blocks, and ends
with a layer norm and a projection to the 512 numbers.

#### Positional embeddings
Both positional embedding pictures show the same idea: after the image has been cut into a 7x7
grid and passed on as a list, the model still "knows" where each patch was. Patches that are
neighbours, in the same row or in the same column, have more similar position codes. The model
learned this layout during training, without being told which patches are next to each other.
A symmetry is also visible: positions mirrored across the image are more similar than expected.

#### Convolution layer
768 channels leave the convolution layer. The first 64 filters show stripes of different
fineness, edges and colour blobs: the basic patterns from which later layers build the
fingerprint. These pictures are a property of the trained CLIP model and look the same for
any dataset.

#### Residual attention blocks
`group_fit.py` reads the output of selected blocks with forward hooks and shows it on one
thumbnail: the strength of each patch (norm) and the three main directions of variation (PCA,
shown as colours). From local tests: the 5th block tends to separate people and faces from the
background, early blocks are mostly horizontal bands, and the second to last block latches onto
the backgrounds. The black bars added to make the 16:9 thumbnail square are clearly treated as their
own region.

### Reflections on the groups

The fingerprints are grouped (HDBSCAN, KMeans as fallback) and drawn on a 2-D map. Only a few
thumbnails fit their group badly (membership ≤ 0.1: 20 of 6,656 in run v1), and they sit on the
borders between groups rather than being outliers.

#### Lowest-membership thumbnails
By printing them out we notice that they are unusual thumbnails, with features that are not
common among others, like faces in different places, a different font or colour of text.
Comparing each weak thumbnail with the leader of its group (highest membership) and with its
nearest neighbour on the map adds a second view: they are border cases between groups, their
nearest neighbour often shows the same product, while the group leader can look quite
different. This fits the project's limitation that the groups partly follow product type.
