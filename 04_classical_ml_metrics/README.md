# 04 - Classical ML, Losses, Optimizers, Metrics

End-to-end classical ML with leakage-free pipelines, plus the losses, optimizers, and metrics used everywhere.

## Planned notebooks

- `01_classical_ml_pipeline.ipynb` - sklearn Pipeline, splits, cross-validation, leakage, model comparison, metrics, ROC-AUC vs PR-AUC, threshold tuning
- `02_supervised_models.ipynb` - LogReg, SVM, KNN, Decision Tree, Random Forest, Gradient Boosting
- `03_unsupervised_clustering_density.ipynb` - K-means, DBSCAN, GMM, PCA, density estimation / anomaly detection
- `04_losses.ipynb` - MSE/MAE/Huber, BCE, cross entropy, BCEWithLogits, focal loss
- `05_optimizers.ipynb` - SGD, Momentum, Adam, AdamW
- `06_metrics_classification.ipynb` - accuracy/precision/recall/F1, ROC/PR, confusion matrix, thresholds
- `07_metrics_detection_segmentation_retrieval.ipynb` - IoU, mAP, Dice, Recall@k, MRR, nDCG
- `08_class_imbalance_focal_loss.ipynb` - resampling/SMOTE, class weights, focal loss, threshold tuning, PR-AUC
- `09_hyperparameter_optimization.ipynb` - grid/random/Bayesian (Optuna) search, successive halving/Hyperband, nested CV
- `10_feature_engineering.ipynb` - KBinsDiscretizer binning, categorical encoding (one-hot/ordinal/target), scaling, skew transforms, interactions, leakage-safe ColumnTransformer/Pipeline
- `11_recommender_systems.ipynb` - neighborhood CF, matrix factorization (SGD), two-tower retrieval, ranking metrics (Precision/Recall@k, MAP, nDCG), cold start / popularity bias
