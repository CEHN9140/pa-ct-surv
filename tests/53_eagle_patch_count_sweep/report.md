# Thesis-matched exploratory sweep

| setting     |   train_cindex_mean |   train_cindex_std |   val_cindex_mean |   val_cindex_std |   train_loss_mean |   train_loss_std |   val_loss_mean |   val_loss_std |   auc_36m_mean |   auc_36m_std |   auc_60m_mean |   auc_60m_std |   gap_mean |   gap_std |
|:------------|--------------------:|-------------------:|------------------:|-----------------:|------------------:|-----------------:|----------------:|---------------:|---------------:|--------------:|---------------:|--------------:|-----------:|----------:|
| patches_10  |            0.816618 |          0.0696004 |          0.751241 |        0.0241475 |           5.23329 |         0.430289 |         4.35283 |       0.270366 |       0.797899 |     0.025499  |       0.769505 |     0.0501562 |  0.065377  | 0.0908383 |
| patches_100 |            0.825794 |          0.0494725 |          0.752235 |        0.0198446 |           5.23044 |         0.303915 |         4.27316 |       0.142702 |       0.791503 |     0.0185429 |       0.772833 |     0.0508636 |  0.0735594 | 0.0509021 |
| patches_200 |            0.824688 |          0.0489421 |          0.75173  |        0.0226613 |           5.24437 |         0.295869 |         4.32262 |       0.198617 |       0.791431 |     0.0182826 |       0.769707 |     0.0551368 |  0.0729576 | 0.0587112 |
| patches_50  |            0.854842 |          0.0381773 |          0.751016 |        0.0186523 |           5.03993 |         0.285185 |         4.33935 |       0.156759 |       0.791613 |     0.0194826 |       0.776724 |     0.045205  |  0.103826  | 0.0497157 |
| patches_500 |            0.829154 |          0.0679309 |          0.751134 |        0.0237105 |           5.16106 |         0.485124 |         4.37096 |       0.277707 |       0.797079 |     0.012428  |       0.770727 |     0.0593441 |  0.0780204 | 0.0795735 |

Matched EAGLE Top25 / PAMT Top2 GPU control (experiment52): Train C=0.8554, Val C=0.7536, AUC36=0.7971, AUC60=0.7695. All patch-count variants reuse previously saved full Virchow2 embeddings and the original frozen CHIEF ranking; no new feature extraction is required.


Single seed, Outer Val selects checkpoint; not independent or nested validation. TopK uses original summed loss; loss scale changes with K. For patch count, insufficient bags retain all available patches.
