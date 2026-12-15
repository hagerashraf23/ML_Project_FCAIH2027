# Machine Learning Project: Sport INFO

Faculty of Computers & Artificial Intelligence, Capital University

An end-to-end machine learning project on three types of data, wrapped in a single Gradio app:

| Part | Data | Task | Models |
|---|---|---|---|
| A | Numerical | Regression: predict a team's expected goals (`xg`) in a match | Linear Regression, KNN Regressor |
| B | Images | Classification: identify a sports ball (4 classes) | Logistic Regression, KNN Classifier, K-Means (+ SVM) |
| C | Text | Classification: BBC news topic (5 classes) | Logistic Regression, Linear SVM (+ Hard Voting and Stacking ensembles) |
| D | GUI | Gradio app with one page per part (Numerical, Image, Text) | Loads the saved models, never retrains |

**Bonus work included:** Linear Regression and KNN implemented from scratch with NumPy and compared with scikit-learn (Part A); Hard Voting and Stacking ensembles (Logistic Regression + Linear SVM + Complement Naive Bayes) compared with the best base model using **validation** macro-F1; the test set is kept for the final evaluation only (Part C).

---

## 1. Repository structure

```
ML_Project_FCAIH2027/
├── Regression/
│   └── regression.ipynb                 # Part A
├── Image classfication/
│   ├── ball_classification.ipynb        # Part B (runs on Google Colab or locally)
│   └── image_model.pkl                  # Part B: saved image model
├── Text classfication/
│   ├── Part_C_Text_Classification_Final.ipynb   # Part C notebook (the source of truth for Part C)
│   ├── text_cleaning.py             # text-cleaning function; imported by the GUI (the notebook has its own identical copy)
│   ├── models/                          # Part C models saved by the notebook (5 files, see section 5)
│   │   ├── c_logreg_pipeline.pkl
│   │   ├── c_logreg.pkl
│   │   ├── c_svm_pipeline.pkl
│   │   ├── c_svm.pkl
│   │   └── c_tfidf.pkl
│   └── figures/                         # Part C figures saved by the notebook (6 files, see section 5)
│       ├── confusion_matrix_lr.png
│       ├── confusion_matrix_svm.png
│       ├── lr_learning_curve.png
│       ├── lr_tuning_C.png
│       ├── svm_learning_curve.png
│       └── svm_tuning_C.png
├── GUI/
│   └── app.py                           # Part D (Gradio)
├── Test_Cases/
│   └── text_test_articles.txt           # 50 articles written for testing Part C (not from the BBC dataset)
├── data/
│   ├── matches.csv                      # Part A dataset
│   └── bbc-news-data.csv                # Part C dataset (tab-separated)
├── models/
│   ├── lr_model.joblib                  # Part A: Linear Regression pipeline
│   ├── knn_model.joblib                 # Part A: KNN Regressor pipeline
│   └── c_final_pipeline (1).pkl         # Part C: copy of the final Logistic Regression pipeline, renamed for the GUI
├── requirements.txt
└── README.md
```

The folder names `Image classfication` and `Text classfication` keep the original spelling because the GUI builds its paths from them (`GUI/app.py`). Do not rename them, and do not rename `models/c_final_pipeline (1).pkl` without changing the path in `GUI/app.py`.

## 2. Installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/hagerashraf23/ML_Project_FCAIH2027.git
cd ML_Project_FCAIH2027

python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`scikit-learn` is pinned to **1.6.1** on purpose. The Part A and Part C models were saved with this version, and loading models with a different version can fail or give different predictions. The Part B model `image_model.pkl` was saved with scikit-learn 1.5.2 (printed by the notebook); it loads under 1.6.1 but scikit-learn prints a version warning.

The Image page of the GUI extracts MobileNetV2 features with `keras`, so `tensorflow` must be installed (it is listed in `requirements.txt`). The first image prediction downloads the MobileNetV2 ImageNet weights, so it needs an internet connection.

`nltk` is not needed: Part C uses the stopword list built into scikit-learn.

## 3. Datasets

| Part | Dataset | Size | Source |
|---|---|---|---|
| A | Premier League team match logs, 2020-09 to 2022-04 (23 teams) | 1,389 rows, 28 columns | `data/matches.csv`, as released by Dataquest (project walkthrough "football matches"), originally collected from FBref. Source: https://github.com/dataquestio/project-walkthroughs/tree/master/football_matches (FBref: https://fbref.com) |
| B | Sports balls - multiclass image classification (Kaggle, Samuel Cortinhas). **4 of its 15 classes are used**: volleyball, shuttlecock, bowling ball, baseball | 1,701 images used (the full dataset has 15 classes and over 9,000 images) | https://www.kaggle.com/datasets/samuelcortinhas/sports-balls-multiclass-image-classification. The images are not in the repo. The 4 class folders used by the notebook are on Google Drive (Drive link: **TODO**) |
| C | BBC News Archive | 2,225 articles (2,125 after removing exact duplicates), 5 categories | https://www.kaggle.com/datasets/hgultekin/bbcnewsarchive (a copy is in `data/bbc-news-data.csv`) |

Only the raw data is used. All cleaning, encoding, scaling, resizing and text cleaning is done in the notebooks.

## 4. How to run each part

Run each notebook top to bottom with **Restart & Run All**.

### Part A: Regression (`Regression/regression.ipynb`)
The notebook reads `matches.csv` from its own folder and saves `lr_model.joblib` and `knn_model.joblib` to the current folder. Copy `data/matches.csv` next to the notebook, or change the path to `../data/matches.csv`, then run all cells. Copy the saved `.joblib` files into `models/` afterwards.

### Part B: Images (`Image classfication/ball_classification.ipynb`)

The notebook works on Google Colab or locally and classifies sports-ball images into four classes.

1. Download the four image folders from the dataset source in Section 3 (or use the shared Drive folder): `volleyball/`, `shuttlecock/`, `bowling_ball/` and `baseball/`.
2. Keep the four folders together inside one parent folder. Each folder should contain the images belonging to that class.
3. **Colab:** upload the parent folder as `MyDrive/MLProject`; the notebook mounts Google Drive automatically.
4. **Local:** edit the `path` variable in the notebook so it points to the parent folder containing the four class folders. The current notebook contains a machine-specific Windows path, so it must be changed on another computer.
5. Run the notebook from top to bottom. It loads and resizes the images, extracts HOG and HSV color-histogram features, trains and evaluates the models, then saves `image_model.pkl` in the current working directory. In Colab, the notebook also downloads the saved file.

The current notebook uses **HOG + HSV color histogram features**. It does not use MobileNetV2.

### Part C: Text (`Text classfication/Part_C_Text_Classification_Final.ipynb`)
1. Install the requirements (the first notebook cell also runs `!pip install -q kagglehub`, which needs a Jupyter or Colab kernel).
2. Open the notebook with `Text classfication/` as the working folder, so that the `models/` and `figures/` folders it creates are the ones already in the repo. (The notebook uses the relative folders `models` and `figures`; run from another folder they are created there instead.)
3. Run all cells. The dataset is downloaded with `kagglehub` (internet required) and read as a tab-separated file. The notebook does **not** read `data/bbc-news-data.csv`, and it does **not** import `text_cleaning.py`; it defines the same cleaning function inside the notebook (the code is identical to the `.py` file).

### Part D: GUI
```bash
python GUI/app.py
```
Open the local address printed in the terminal (usually http://127.0.0.1:7860). The app has three pages, selected with the **Numerical**, **Image** and **Text** buttons:

- **Numerical:** enter shots, distance, penalty attempts, venue, day and formation, and get the predicted xG from both the Linear Regression and the KNN pipeline. Negative predictions are shown as 0.
- **Image:** upload a photo of a ball and get the class probabilities. The GUI's image preprocessing and feature extraction must match the saved image model; see the Part B GUI integration note above.
- **Text:** type an English news text and get the topic probabilities for the 5 BBC categories (TF-IDF + Logistic Regression pipeline). See section 5, Part C, "How the GUI uses the Part C files".

The GUI only loads the saved models. It does not train anything.

## 5. Method and results

Random seeds are fixed (`random_state=42`) in every split and in every model that uses randomness. In every part the test set is evaluated only after the models and hyperparameters are chosen; how each part chose them is described below (validation set for Part A and Part C, 5-fold cross-validation on the training set for Part B).

### Part A: Regression

- **Target:** `xg` (continuous). **Features:** `sh`, `dist`, `pkatt` (numerical) and `venue`, `day`, `formation` (categorical).
- **EDA:** summary statistics, histogram of `xg`, histograms of the numerical features, correlation heatmap.
- **Preprocessing:** median imputation + `StandardScaler` for numerical columns; most-frequent imputation + one-hot encoding (`handle_unknown='ignore'`) for categorical columns. This gives **28 features**. Median is used because it is not affected by outliers; scaling matters for KNN, which relies on distances. Scalers, encoders and imputers are fitted on training data only.
- **Split:** 70 / 15 / 15 → train 971, validation 209, test 209.
- **Tuning:** `k` from 1 to 49 on the validation set → **best k = 15** (sklearn and from scratch).
- **From scratch:** Linear Regression with batch gradient descent (lr = 0.05, 3000 epochs) and KNN, both NumPy only.

Test set results:

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression (sklearn) | 0.3111 | 0.3950 | 0.7021 |
| KNN Regressor, k = 15 (sklearn) | 0.3324 | 0.4177 | 0.6669 |
| Linear Regression (from scratch) | 0.3109 | 0.3950 | 0.7021 |
| KNN Regressor, k = 15 (from scratch) | 0.3321 | 0.4173 | 0.6675 |

Linear Regression is better than KNN on every metric. The from-scratch versions match scikit-learn almost exactly, which confirms that gradient descent converged to the same solution as the closed-form fit. Predicted vs Actual plots for every model are in the notebook.

*Caveat:* `xg` is itself computed from shot data, so features such as `sh`, `dist` and `pkatt` are closely related to the target by construction. The R² should be read with this in mind.

### Part B: Image classification

#### Dataset and preprocessing

- **Task:** multiclass image classification of four sports-ball categories selected from the 15 classes in the Kaggle dataset.
- **Classes and image counts:** volleyball (432), shuttlecock (429), bowling ball (440) and baseball (400), for **1,701 images** in total.
- **Image loading:** images that cannot be read are skipped. Valid images are resized to **128 × 128** pixels.
- **Feature extraction:** the current notebook uses a combined feature vector:
  - **HOG (Histogram of Oriented Gradients)** on grayscale images, with 9 orientations, 16 × 16 pixels per cell, 2 × 2 cells per block and L2-Hys block normalization.
  - **HSV color histogram** with 8 hue bins, 4 saturation bins and 4 value bins. The histogram is normalized before it is concatenated with the HOG vector.
  - The resulting combined vector contains **1,892 features** per image.
- **Split:** stratified 80 / 20 train-test split (`random_state=42`): **1,360 training images** and **341 test images**. The same split is used for all four models.
- **Preprocessing inside each model pipeline:** `StandardScaler` followed by `PCA(n_components=0.90)`. Both transformations are fitted within the pipeline, so cross-validation fits them using only the corresponding training fold.
- **Hyperparameter tuning:** `GridSearchCV` with **5-fold cross-validation** on the training set. The test set is held out for final evaluation.

#### Models and selected hyperparameters

| Model | Search space | Best cross-validation setting |
|---|---|---|
| Logistic Regression | `C`: 0.001, 0.01, 0.1, 1, 10 | `C = 0.001` |
| KNN | `n_neighbors`: 3, 5, 7, 9, 11, 15, 21; weights: uniform / distance; metric: euclidean / manhattan / cosine | `k = 9`, distance weights, cosine distance |
| K-Means | `n_clusters`: 4, 8, 16, 32 | 32 clusters |
| SVM (RBF) | `C`: 0.1, 1, 10, 100; gamma: scale, 0.001, 0.0001 | `C = 10`, `gamma = 0.001` |

For K-Means, each cluster is assigned the most frequent true class among the training samples in that cluster. Its Silhouette score is calculated on the PCA-transformed test features.

#### Results

The following are the scores printed by the current notebook. CV is the best mean 5-fold cross-validation accuracy on the training set; Test is accuracy on the held-out test set.

| Model | Best CV accuracy | Test accuracy |
|---|---:|---:|
| Logistic Regression | 0.613 | 0.569 |
| KNN | 0.658 | 0.639 |
| K-Means | 0.496 | 0.478 |
| **SVM (RBF)** | **0.693** | **0.721** |

The SVM achieved the highest cross-validation score and the highest test accuracy among the four models. Its test-set classification report was:

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Volleyball | 0.68 | 0.67 | 0.67 | 87 |
| Shuttlecock | 0.82 | 0.74 | 0.78 | 86 |
| Bowling Ball | 0.67 | 0.77 | 0.72 | 88 |
| Baseball | 0.74 | 0.70 | 0.72 | 80 |
| **Accuracy** |  |  | **0.72** | **341** |
| Macro average | 0.73 | 0.72 | 0.72 | 341 |
| Weighted average | 0.73 | 0.72 | 0.72 | 341 |

The K-Means Silhouette score on the test set was **0.0231**. Confusion matrices and per-class precision, recall and F1-score are generated by the notebook for each model.

#### Saved model

The notebook selects the model with the highest cross-validation accuracy: the **SVM (RBF)** pipeline using HOG + HSV color features, `C = 10` and `gamma = 0.001`. The complete fitted pipeline (StandardScaler → PCA → SVM) is saved as:

```text
image_model.pkl
```

The notebook reloads the saved file and checks that its predictions reproduce the test accuracy (**0.721**). The model was saved using **scikit-learn 1.10.0** in the reported run.


### Part C: Text classification

Everything in this section comes from `Part_C_Text_Classification_Final.ipynb` and its outputs. **Validation** results were used to choose hyperparameters and the final model; **test** results are only reported.

#### Dataset and classes

- **Source:** BBC News Archive, Kaggle: https://www.kaggle.com/datasets/hgultekin/bbcnewsarchive. File `bbc-news-data.csv`, tab-separated, with the columns `category`, `filename`, `title` and `content`. No missing values and no empty titles or contents.
- **Size:** 2,225 articles → **2,125 articles** after removing exact duplicates.
- **Classes (5):** business, entertainment, politics, sport, tech.

| Class | Original | After duplicate removal | Train | Validation | Test |
|---|---|---|---|---|---|
| business | 510 | 503 | 352 | 74 | 77 |
| entertainment | 386 | 369 | 260 | 55 | 54 |
| politics | 417 | 403 | 280 | 62 | 61 |
| sport | 511 | 503 | 352 | 76 | 75 |
| tech | 401 | 347 | 243 | 52 | 52 |
| **Total** | 2,225 | 2,125 | 1,487 | 319 | 319 |

#### Duplicate handling

- No row is a full duplicate of another (the `filename` column differs), but 196 rows belong to groups of articles with the same title and the same content. No such group has conflicting labels.
- The title and content are whitespace-normalized, and exact duplicates (same normalized title **and** same normalized content) are removed, keeping the first copy: **100 rows removed** (2,225 → 2,125).
- Articles that share only a title (31 titles) or only a content (35 contents) are kept, because they are different articles.
- After cleaning, 6 cleaned texts are still repeated in the data (different original text that becomes identical after cleaning). These are handled by the grouping in the split (below), so identical cleaned texts never fall in different splits.

#### Text cleaning

The function `clean_text(title, content)` (identical in the notebook and in `text_cleaning.py`) applies, in this order:

1. Join the title and the content with a space.
2. Normalize whitespace.
3. Decode HTML entities.
4. Remove HTML tags.
5. Remove URLs.
6. Remove accents and non-ASCII characters.
7. Convert to lowercase.
8. Keep letters only (a–z): punctuation and numbers become spaces.
9. Remove stopwords: the 318 scikit-learn English stopwords plus 16 contraction fragments (`aren`, `couldn`, `didn`, `doesn`, `don`, `hadn`, `hasn`, `haven`, `isn`, `ll`, `mustn`, `shouldn`, `ve`, `wasn`, `weren`, `wouldn`) = 334 stopwords.
10. Remove words shorter than 2 characters.

The function passes 5 hand-written test examples. Cleaning reduces the number of distinct lowercase tokens from 60,616 to 27,564. Stemming and lemmatization are not applied. Cleaning has nothing to learn from the data, so it is applied to all articles before the split; everything that is learned from data (TF-IDF) is fitted on the training set only.

`clean_single(text)` in `text_cleaning.py` calls `clean_text('', text)`; it is used by the GUI, where there is no separate title.

#### Train / validation / test split

- `StratifiedGroupKFold` with **20 folds** (`shuffle=True`, `random_state=42`), where the **cleaned article text is the group**, so identical cleaned texts always stay in the same fold, and class proportions are kept as far as possible.
- The folds are then combined into **14 folds for training, 3 for validation and 3 for testing**. Instead of assigning folds in order, the notebook searches all combinations of test and validation folds and keeps the one whose class proportions and sizes are closest to the whole dataset and to the 70 / 15 / 15 targets. The search uses only class counts and fold sizes, no model.
- Selected folds: train 1, 2, 3, 5, 6, 7, 8, 10, 11, 14, 15, 17, 19, 20; validation 9, 12, 18; test 4, 13, 16.
- Sizes: **1,487 / 319 / 319** (70% / 15% / 15%). The class proportions are very close in the three splits (for example business 23.67%, 23.20%, 24.14%; stratification is approximate, not exact).
- Checks in the notebook: no cleaned text appears in more than one split, and every article is assigned exactly once.

#### TF-IDF features

`TfidfVectorizer` fitted on the **training set only**, then applied to the validation and test sets:

| Parameter | Value |
|---|---|
| `ngram_range` | `(1, 1)` (unigrams) |
| `min_df` | `3` |
| `max_df` | `0.8` |
| `max_features` | `None` |
| `sublinear_tf` | `True` |
| `stop_words` | `None` (stopwords are already removed by the cleaning) |
| other parameters | scikit-learn defaults (`lowercase=True`, `norm='l2'`, `use_idf=True`, `smooth_idf=True`, default token pattern) |

Result: **10,076 features**. Matrix shapes: 1,487 × 10,076 (train), 319 × 10,076 (validation), 319 × 10,076 (test).

#### Logistic Regression

- **Implementation:** `sklearn.linear_model.LogisticRegression(solver='lbfgs', max_iter=1000, random_state=42, C=..., class_weight=...)` (L2 penalty, the default).
- **Baseline:** default settings (`C = 1.0`): validation accuracy 0.9781, macro-F1 0.9771.
- **Hyperparameter selection (validation set, not cross-validation):** every combination of `C` in {0.1, 1, 10, 100, 1000} and `class_weight` in {`None`, `'balanced'`} (10 models) is trained on the training set and scored on the validation set. The best validation **macro-F1** wins; ties go to the smaller `C`, then to `class_weight=None`. None of the 10 runs gave a convergence warning.
- **Selected:** `C = 10`, `class_weight = None` (validation accuracy 0.9781, macro-F1 0.9778).

Best validation results (the full table is in the notebook):

| C | class_weight | Validation accuracy | Validation macro-F1 |
|---|---|---|---|
| **10 (selected)** | None | 0.9781 | 0.9778 |
| 1000 | balanced | 0.9781 | 0.9771 |
| 1000 | None | 0.9781 | 0.9771 |
| 1 | None | 0.9781 | 0.9771 |
| 10 | balanced | 0.9749 | 0.9749 |
| 1 | balanced | 0.9749 | 0.9749 |
| 100 | balanced / None | 0.9749 | 0.9741 |
| 0.1 | balanced | 0.9718 | 0.9712 |
| 0.1 | None | 0.9154 | 0.9129 |

The final model is retrained on the training set only with the selected values.

#### Linear SVM

- **Implementation:** `sklearn.svm.LinearSVC(C=..., max_iter=10000, random_state=42)` (default squared-hinge loss, L2 penalty, one-vs-rest).
- **Baseline:** default `C = 1.0`: validation accuracy 0.9718, macro-F1 0.9709.
- **Hyperparameter selection (validation set, not cross-validation):** `C` in {0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50, 100}, each trained on the training set and scored on the validation set; the best validation **macro-F1** wins, ties go to the smaller `C`.
- **Selected:** `C = 0.1` (validation accuracy 0.9749, macro-F1 0.9741).

| C | Training accuracy | Validation accuracy | Validation macro-F1 |
|---|---|---|---|
| 0.01 | 0.9583 | 0.9091 | 0.9059 |
| 0.05 | 0.9960 | 0.9718 | 0.9709 |
| **0.1 (selected)** | 0.9980 | 0.9749 | 0.9741 |
| 0.5 | 1.0000 | 0.9718 | 0.9712 |
| 1 | 1.0000 | 0.9718 | 0.9709 |
| 5 | 1.0000 | 0.9718 | 0.9709 |
| 10 | 1.0000 | 0.9718 | 0.9709 |
| 50 | 1.0000 | 0.9749 | 0.9739 |
| 100 | 1.0000 | 0.9749 | 0.9739 |

The training accuracy is 1.0 for every `C` from 0.5 upward.

#### Where cross-validation is used (and where it is not)

Cross-validation is **not** used to choose any hyperparameter in Part C: there is no `GridSearchCV` or `cross_val_score`; Logistic Regression, Linear SVM and Complement Naive Bayes are all tuned on the validation set. It appears in two places only:

| Where | What it does |
|---|---|
| **Learning curves** (Logistic Regression and Linear SVM) | `learning_curve` on the **training set only**, with the already-selected hyperparameters, `cv=5` (scikit-learn turns this into stratified 5-fold for a classifier), 8 training sizes from 10% to 100%, `scoring='accuracy'`. Each run is a pipeline with a fresh TF-IDF, so TF-IDF is refitted inside every fold. It is a diagnostic of how accuracy changes with the amount of training data. It is not used to choose hyperparameters or the final model. |
| **Stacking ensemble** | The meta-model (a Logistic Regression) is trained on out-of-fold predictions of the three base models, produced with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` inside the training set. This is how stacking is built, not a tuning step. |

The 20-fold `StratifiedGroupKFold` is used only to construct the train / validation / test split, not for cross-validated evaluation.

#### Test results (each model evaluated on the 319 test articles)

| Model | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro-F1 | Test errors |
|---|---|---|---|---|---|
| Logistic Regression (C = 10) | 0.9781 | 0.9778 | 0.9812 | 0.9804 | 6 |
| Linear SVM (C = 0.1) | 0.9749 | 0.9741 | 0.9749 | 0.9741 | 8 |
| Hard Voting (LR + SVM + NB) | 0.9781 | 0.9778 | 0.9781 | 0.9774 | 7 |
| Stacking (LR + SVM + NB) | 0.9781 | 0.9778 | 0.9812 | 0.9810 | 6 |

Per-class test results:

| Class | LR precision | LR recall | LR F1 | SVM precision | SVM recall | SVM F1 | Support |
|---|---|---|---|---|---|---|---|
| business | 0.9868 | 0.9740 | 0.9804 | 0.9740 | 0.9740 | 0.9740 | 77 |
| entertainment | 1.0000 | 0.9630 | 0.9811 | 1.0000 | 0.9630 | 0.9811 | 54 |
| politics | 0.9531 | 1.0000 | 0.9760 | 0.9524 | 0.9836 | 0.9677 | 61 |
| sport | 0.9868 | 1.0000 | 0.9934 | 0.9740 | 1.0000 | 0.9868 | 75 |
| tech | 0.9804 | 0.9615 | 0.9709 | 0.9800 | 0.9423 | 0.9608 | 52 |
| macro average | 0.9814 | 0.9797 | 0.9804 | 0.9761 | 0.9726 | 0.9741 | 319 |

**Confusion matrix, Logistic Regression** (test set; rows = true class, columns = predicted class):

| True \ Predicted | business | entertainment | politics | sport | tech |
|---|---|---|---|---|---|
| business | 75 | 0 | 1 | 0 | 1 |
| entertainment | 0 | 52 | 2 | 0 | 0 |
| politics | 0 | 0 | 61 | 0 | 0 |
| sport | 0 | 0 | 0 | 75 | 0 |
| tech | 1 | 0 | 0 | 1 | 50 |

The Linear SVM confusion matrix (counts, normalized, and errors only) is in `figures/confusion_matrix_svm.png`; the ensemble confusion matrices are shown in the notebook only.

**Sanity checks (validation set):** always predicting the most frequent class gives accuracy 0.2320, and the same Linear SVM trained on shuffled labels gives 0.2288, against 0.9749 for the real model, so the high scores are not caused by a bug or by leakage between splits.

#### Logistic Regression vs Linear SVM

- Logistic Regression is slightly ahead on validation (macro-F1 0.9778 vs 0.9741) and on test (313 vs 311 correct articles out of 319).
- On the 8 test articles where at least one of the two models is wrong, both are wrong on 6, Logistic Regression alone is right on 2 and the SVM alone on 0. An exact McNemar test gives p = 0.5, so the difference is **not statistically significant**.
- Both are linear models on the same TF-IDF features. Logistic Regression minimizes the log-loss; the SVM maximizes the margin (squared hinge loss). The SVM fits the training set perfectly for `C >= 0.5`; the small `C = 0.1` chosen on the validation set limits this.
- Errors: all 6 Logistic Regression errors are also SVM errors; the SVM adds `politics/017` and `tech/140`. The most frequent confusion is entertainment → politics (2 articles: `entertainment/202` and `entertainment/257`). Other errors: `business/243` → tech, `business/255` → politics, `tech/133` → business, `tech/144` → sport. Most errors are articles whose topic overlaps with another category; TF-IDF ignores word order and context. Sport is the easiest class (F1 ≥ 0.987 for both models).

#### Ensemble models (bonus)

Three base models, trained on the training set only: Logistic Regression (C = 10), Linear SVM (C = 0.1) and `ComplementNB` (`alpha = 0.01`, chosen on the validation set from {0.01, 0.05, 0.1, 0.3, 0.5, 1.0} by macro-F1, validation macro-F1 0.9745).

- **Hard Voting:** `VotingClassifier(voting='hard')`; each model votes and the class with the most votes wins (a tie goes to the first class in alphabetical order).
- **Stacking:** `StackingClassifier` with a Logistic Regression meta-model (`max_iter=1000`, default `C`), `cv=StratifiedKFold(5, shuffle=True, random_state=42)` and `stack_method='auto'`.
- The ensembles use the hyperparameters selected above and have no extra tuning.
- **Comparison with the best base model (validation):** the best base model on validation is Logistic Regression. The ensembles are compared with it using **validation macro-F1** (Cell 7.6 in the notebook):

| Model | Validation macro-F1 | Validation errors | Difference vs Logistic Regression |
|---|---|---|---|
| Logistic Regression | 0.9778 | 7 | n/a (best base model) |
| Hard Voting (LR + SVM + NB) | 0.9778 | 7 | +0.0000 (matched) |
| Stacking (LR + SVM + NB) | 0.9778 | 7 | +0.0000 (matched) |

  Neither ensemble improved on Logistic Regression on the validation set; both only matched it.
- **Test set (final evaluation only, not used for any choice):** Hard Voting made one more error than Logistic Regression (7 vs 6). Stacking made the same number of errors (6): it corrected two Logistic Regression errors (`entertainment/257`, `tech/144`) but made two new ones (`politics/017`, `business/211`), and its test macro-F1 is higher by only 0.0006 (0.9810 vs 0.9804), which did not reduce the total number of errors. Four test articles are misclassified by all four models, so the members fail on mostly the same articles.
- The ensembles are not saved to disk.

#### Final selected model and why

**Logistic Regression** (TF-IDF + Logistic Regression with `C = 10`, `class_weight=None`) is the Part C model used by the GUI.

The choice is made on **validation macro-F1**, not on test results. Logistic Regression, Hard Voting and Stacking all reach 0.9778 on validation (Linear SVM: 0.9741), so the ensembles did not improve on Logistic Regression. Because of this tie, the simpler model is preferred: the notebook goes through the models from simplest to most complex and only replaces the current choice when another model is strictly better, so Logistic Regression is kept. The test results (accuracy 0.9812, macro-F1 0.9804) are reported afterwards as the final evaluation and were **not** used in the selection.

A practical note, not part of the notebook's selection criterion: the GUI calls `predict_proba`, which `LinearSVC` does not provide.

#### Saved Part C files

All files are written with `joblib.dump` (joblib format, `.pkl` extension); load them with `joblib.load` under scikit-learn 1.6.1.

| File | Location | Contents | Written by | Used by the GUI |
|---|---|---|---|---|
| `c_logreg_pipeline.pkl` | `Text classfication/models/` | `Pipeline`: `tfidf` (fitted TF-IDF) → `logreg` (Logistic Regression, C = 10) | notebook, Section 5 | No |
| `c_logreg.pkl` | `Text classfication/models/` | the Logistic Regression model alone | notebook, Section 5 | No |
| `c_svm_pipeline.pkl` | `Text classfication/models/` | `Pipeline`: `tfidf` → `svm` (Linear SVM, C = 0.1) | notebook, Section 6 | No |
| `c_svm.pkl` | `Text classfication/models/` | the Linear SVM model alone | notebook, Section 6 | No |
| `c_tfidf.pkl` | `Text classfication/models/` | the fitted `TfidfVectorizer` (10,076 features) | notebook, Section 6 | No |
| `c_final_pipeline (1).pkl` | `models/` (repo root) | `Pipeline`: `tfidf` → `clf` (Logistic Regression, C = 10, `class_weight=None`): a copy of the final Part C Logistic Regression pipeline | copied from the final Part C Logistic Regression pipeline and renamed to the file name the GUI expects | **Yes** |

Every pipeline expects **already cleaned text**, so clean first:

```python
import importlib.util, joblib

spec = importlib.util.spec_from_file_location("text_cleaning", "Text classfication/text_cleaning.py")
cleaner = importlib.util.module_from_spec(spec); spec.loader.exec_module(cleaner)

pipeline = joblib.load("models/c_final_pipeline (1).pkl")
probs = pipeline.predict_proba([cleaner.clean_single("The team won the match and the striker scored two goals")])[0]
print(dict(zip(pipeline.classes_, probs)))      # classes: business, entertainment, politics, sport, tech
```

#### Figures

Saved in `Text classfication/figures/` by the notebook:

| File | Content |
|---|---|
| `lr_tuning_C.png` | Logistic Regression: validation accuracy and macro-F1 against `C` (`class_weight=None`) |
| `svm_tuning_C.png` | Linear SVM: training and validation accuracy against `C` |
| `lr_learning_curve.png` | Logistic Regression learning curve (training accuracy and 5-fold cross-validation accuracy). In the saved figure, training accuracy stays at 1.00 and cross-validation accuracy rises to about 0.98 |
| `svm_learning_curve.png` | Linear SVM learning curve (same setup) |
| `confusion_matrix_lr.png` | Logistic Regression test confusion matrix |
| `confusion_matrix_svm.png` | Linear SVM test confusion matrices (counts, normalized by true class, errors only) |

Plots that are shown in the notebook but **not saved as files**: the EDA plots (category distribution, article length), the confusion matrices of Hard Voting and Stacking, and the per-class F1 comparison of the four models. The project report contains the main tables and figures.

#### How the GUI uses the Part C files

When `GUI/app.py` starts, it:
1. loads `models/c_final_pipeline (1).pkl` with `joblib.load`;
2. loads `Text classfication/text_cleaning.py` with `importlib` and takes its `clean_single` function.

When a user presses Predict on the Text page, the GUI cleans the typed text with `clean_single`, calls `predict_proba` on the pipeline, and shows the probability of each of the 5 categories (the top one is highlighted). If the cleaned text is empty, the GUI asks for English text. The GUI does not use the files in `Text classfication/models/`, and it never trains.

#### Part C limitations

- TF-IDF ignores word order and meaning (for example, football as a sport vs a football video game).
- The dataset is small, comes from one source and is in English; on 319 test articles the accuracy has a margin of about ±1.5 percentage points.
- Some articles belong to overlapping topics and a few labels are debatable.
- The Arabic text bonus is not claimed.

## 6. Reproducibility

- `random_state=42` is fixed in every split and every model that uses randomness.
- Use the pinned `scikit-learn==1.6.1` from `requirements.txt` to load the saved models.
- The Part C notebook prints SHA-256 fingerprints (first 16 characters) of the article IDs and of the TF-IDF vocabulary so that a re-run can be checked: cleaned data `b97f712443c9995e`, train `183dbcde9e18f709`, validation `fa7217dabc413590`, test `8fbca1cd31e1d902`, TF-IDF feature names `6f7678ff5ff04467`.

## 7. Current limitations

- The image dataset is not in the repository (it is stored on Google Drive).
- Part C uses an English dataset, so the Arabic text bonus is not claimed.

## 8. Team

| GitHub account | Name | Student ID | Contribution |
|---|---|---|---|
| hagerashraf23 / Hager Ashraf | TODO | TODO | Part A (Regression), repository setup |
| Naira_Ayman | TODO | TODO | Part C (Text classification), report |
| mariamayman540 | TODO | TODO | Part C (cleaning, splitting, Logistic Regression) |
| Alfaran288 | TODO | TODO | Part D (GUI), Part B notebook |
| TODO | TODO | TODO | TODO |
| TODO | TODO | TODO | TODO |

The contribution column is taken from the commit history. Please edit it to match the real division of work.
