## Reflections on the architecture of the model

The model our team used to tackle the problem of thumbnail-viewcount association was twofold. The first part, the CLIP ViT-B/32, was used to transform the inputs from thumbnail images, to 512-element float-lists, that is embeddings. On these embeddings, we have later run a classification head to classify the images, whether they belonged to the top-viewed videos on the channel or not.

Whilst the classification head is nothing to write home about, we may wish to consider the architecture of CLIP, to understand how it works and how well it performs.

### CLIP architecture

Upon running group_fit.py, we are awarded with the full architecture of the CLIP model. These are three main parts of the model, that is the VisionTransformer layer at first, and the Transformer layer at second, with Embedding and Layernorm at the end that contract the output to the desired (512,) shape.

Of the VisionTransformer layer, we see the important parts being a 2d convolution layer, and a Transformer full of 12 residual attention blocks. These can all be viewed in human-only/results after running group_fit.py.

Of the Transformer layer, we see the residual attention blocks here again. These will not be as thoroughly investigated here, as they show the same patterns of learning as the VisTransform layer before.

#### Positional Embeddings
Both positional embeddigns pictures formulate the same idea: CLIP has learned that, after the image has been cut up into a 7x7 grid and passed into the later layers as a list, some parts of the list impact the output of others. That is to say, there is greater correlation between the embeddings of patches that are neighbors, or patches in the same column, or patches in the same row, or patches that are all in corners. This is clear indication that the model has been trained to think "Patch 13 is similar to patch 14", despite not being explicitly stated that these patches are next to each other.

What comes as a surprise is that certain patches, which human intuition would discount at first glance, are important. A symmetry becomes visible, that means the model considers symmetrical elements to be impactful on each other.

#### Convolutional layer
There are 768 channels that exit the convolutional layer. From the produced image we can read that each one of them encodes a different frequency, which is later used to produce the desired embeddings. It serves to think about how the model managed to produce such diverse range of weights during its training. An image processed by this layer will be thoroughly analyzed, perhaps revealing some interesting patterns that are later pushed through the residual attention blocks, and impact the embedding that we humans would not otherwise notice.

#### Residual Attention Blocks
Of the twelve blocks in each of these layers, the program group_fit.py can extract the attention by using forward hooks, and visualizing them on the original image that's being pushed through. Notice that, as blocks change, so change not only the norm (intensity) of the attention, but also the parts of the image which the attention groups each focus on.

From personal local tests, I would recommend the 5th block, which seems to highlight faces, the second, which is mostly horizontal-based, and the second to last, which latches onto the backgrounds. In each of these we can see the positional embeddings at work again: a patch of black has little to no attention, unless there is an element in the same column that makes it so, or perhaps an interesting element in a symmetrical position opposite of the one we're considering.

## Reflections on the result of the model

It is undeniable that the pipeline achieves results, and can reliably predict how well a video will perform in a channel, based only on its thumbnail. But how well does it really do? Let's see some results.

#### Scattered groups
The CLIP embedding head produces 512-number embeddings for each thumbnail. That is a lot of dimensions. When reduced to 2, and grouped using another algorithm (HDBScan, KMeans), a few interesting patterns emerge.

Firstly, we notice that there are very few elements for whom the grouping algos are unsure to which group they are supposed to belong. That's good, it means that CLIP's embedding is **quasi-isometric**, and will allow the classification head to distinct well-performing videos. There is even an argument being made for different styles of thumbnails being grouped together despite being of different channels. That's also good, it means that well-performing videos from different channels share enough commonalities to group them together.

#### Comparison of lowest-membership elements
Back again with the grouping, we can then take a closer look at the elements for which the algorithm is unsure where to group them. By printing them out we notice that they are very unusual thumbnails, with features that are not common among others, like faces in different places, a different font or color of text.

When comparing them visually with the 'leader' of the group (highest-membership element) and its topographical nearest neighbor, we yet again can see how CLIP's embeddings show great premise, and even when grouping algorithms err or falter, the images are still similar to each other, maybe superficially so.

### KNN scores
To finally analyze the performance of the classification head, we can compare it to a simple K-nearest-neighbors algorithm, using the 512-embedding form from CLIP. The program gives each element a knn-score based on the elements that are of *different channels* and *well performing* (label=top). Then, an AUC score for both them and the model predictions will let us define its performance. This and a shuffled-band test gives good insights into the effectiveness.

#### KNN/Model AUC by channel
The plots that are produced by knn_neighbours.py tell us a lot. Whilst I cannot speak for all examples (there's bound to be differences, at least with channel selection), I can speak about my own example, and the example on our fabricated, fake dataset.

In general, the KNN AUC scores rank above their shuffled-band interval, indicating good ability to distinguish the weak thumbnails from the strong. So does the model, whose plot is shown underneath. The AUC/channel ranging above the shuffled-band interval also means that these predictions are not just lucky guesses; they are based on actual information contained in the thumbnails/embeddings. This shows that both KNN and the model have the ability to use this information.

On fake data, the third channel is the only one on which both KNN and the model fall into the sbr. Above that, we also see that the AUC for both is consistently smaller than the other examples. This indicates to us that the third channel's videos does not have a single distinguishing feature among them, that can indicate its good performance. The views must be spread out evenly with small deviations, or randomly assigned to the images regardless of thumbnail.

This is a failing of the whole model. It shows that in this case, the pipeline has not learned to predict the success of videos. While we can appoint most of the blame to the embeddings of CLIP, the calssifier head is not without error.

#### KNN vs Model
Finally we can compare the KNN's AUC and the model's. When run on the fake data, the graph produced shows KNN outqualifying the model on channel 1, but falling slightly behind on channels 2 and 3 (which as previously mentioned, is a bit of an outlier).

This too is a failing of the model. It indicates that the classifying head can be outdone by a mere KNN algorithm, with k as low as 10.

That being said, KNN scales much worse than the model. Running the test again on true data, larger datasets (more channels, more thumbnails per channel) we see that the model not only produces outputs faster than the KNN algorithm produces scores, but also that the KNN score begins to lag behind the model in the AUC metric, by several percentage points.

As the last comparison of KNN and model, we have done a spearman's rank correlation between the two outputs. With values close and above 0.6, we conclude that the two metrics agree on the performance of a video based on the thumbnail, within the channel, most of the time.