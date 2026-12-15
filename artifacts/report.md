# Evaluation report

Synthetic dataset, seed 42; train 900 / test 300 (stratified). Synthetic accuracy does not imply real-shell accuracy.

| model | accuracy | macro F1 |
|---|---|---|
| softmax_regression | 0.9467 | 0.9470 |
| centroid | 0.9333 | 0.9339 |
| knn_k5 | 0.9367 | 0.9370 |

## Softmax regression confusion matrix

| true \ pred | conch | scallop | clam | whelk |
|---|---|---|---|---|
| conch | 72 | 0 | 0 | 3 |
| scallop | 0 | 69 | 6 | 0 |
| clam | 0 | 3 | 72 | 0 |
| whelk | 0 | 1 | 3 | 71 |
