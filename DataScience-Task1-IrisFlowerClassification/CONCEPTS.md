# Machine learning concepts used in this project

**Supervised classification.** The model learns from examples with known answers (species) and
predicts the class of new examples.

**Features and target.** Features are the four measurements (`X`). The target is the species (`y`).

**Train-test split.** 120 flowers train the model; 30 are hidden until the end to estimate how it
does on unseen data. *Stratified* keeps 10 of each species in the test set.

**Data leakage.** When information from test data influences training, scores look better than
they should. Example: fitting a scaler on all 150 flowers.

**Standardisation.** `StandardScaler` subtracts the mean and divides by the standard deviation,
so no feature dominates just because of its scale.

**Pipeline.** Chains scaling and the classifier so both are fitted on the same training data and
saved together.

**Logistic Regression.** Learns a weighted score for each class and turns the scores into
probabilities. Despite the name, it is a classifier.

**K-Nearest Neighbours.** Looks at the 5 most similar training flowers and takes a vote.

**Random Forest.** Many decision trees, each built on a random sample of data and features,
averaged together.

**Support Vector Machine.** Finds a boundary with the widest margin between classes. The RBF
kernel lets the boundary curve. Calibration converts its scores into probabilities.

**Cross-validation.** The training data is split into 5 folds. Each fold is used once for
validation while the other 4 train. The mean shows typical performance, the standard deviation
shows how much it varies.

**Accuracy.** Share of correct predictions.

**Precision.** Of the flowers predicted as a species, how many really were.

**Recall.** Of the real flowers of a species, how many were found.

**F1-score.** Harmonic mean of precision and recall. **Macro** means: calculate per species,
then average, so each species counts equally.

**Confusion matrix.** Rows are actual species, columns are predicted. Off-diagonal cells are
mistakes.

**Feature importance.** How much each feature helped the Random Forest split the data.
Correlated features (the two petal measurements) share the credit.

**Feature selection.** Deciding which inputs to keep. Here petal measurements alone matched all
four in cross-validation, but all four were kept because the cost of doing so is tiny.

## Questions to practise before your demonstration
1. Why was the test set not used to choose the model?
2. Why does Random Forest not need scaling?
3. Which two species get confused, and why?
4. Would a different `random_state` change the winner? (Try it and see.)
5. What happens if you enter measurements from a flower that is not an Iris?
