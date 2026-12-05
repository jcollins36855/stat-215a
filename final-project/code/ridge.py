"""
Fits a ridge regression for every voxel, for each of the four embeddings.

Input:  the features made by data_processing.ipynb (in processed/) and the fMRI files (in data/)
Output: ridge_<subject>_<embedding>.pkl (the model) and scores_<subject>_<embedding>.pkl
        (its scores) in results folder
"""
import json
import sys
from pathlib import Path

import numpy as np

# ---- Settings ----
PROJECT_DIR = Path(__file__).resolve().parent.parent      # the final-project folder
PROCESSED_DIR = PROJECT_DIR / "processed"
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"  

EMBEDDINGS = ["word2vec", "glove", "bert", "bert_ft"]
ALPHAS = np.logspace(1, 6, 11)    # 11 penalties from 10 to 1,000,000
N_FOLDS = 5                       # 5-fold cross-validation over the 80 non-test stories
SEED = 215                        # same seed as the notebooks, so the folds match
REFIT = True                     # True = redo models that already exist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encoding_utils as eu  # noqa: E402


# Read which stories are train, validation and test
def load_split():
    split = json.load(open(RESULTS_DIR / "train_test_split.json"))
    nontest_stories = sorted(split["train"] + split.get("validation", []))
    test_stories = sorted(split["test"])
    return nontest_stories, test_stories


# Load one embedding's processed features: one table per story
def load_features(name, stories):
    feature_file = np.load(PROCESSED_DIR / f"{name}_features.npz")
    return {story: feature_file[story].astype(np.float32) for story in stories}


# Fit one model: choose penalties, test it, save it
def fit_one(subject, name, features, story_paths, nontest_stories, test_stories):
    # Choose each voxel's penalty with cross-validation, then refit on all 80 non-test stories
    #    run the ridge and save results
    model = eu.fit_ridge_cv(features, story_paths, nontest_stories, ALPHAS, n_folds=N_FOLDS, seed=SEED)
    eu.save_pickle(model, RESULTS_DIR / f"ridge_{subject}_{name}.pkl")

    # Predict the test stories (the only time they are used) and score each voxel
    scores = eu.predict_and_score(model["weights"], features, story_paths, test_stories, seed=SEED)
    scores["null_cc"] = eu.block_permutation_null(scores.pop("null_data"), n_perm=200, block=10, seed=SEED)

    # Keep the cross-validation results too, for our later notebook, cross_validation.ipynb
    for key in ["alphas", "alpha_grid", "cv_corr_best", "cv_corr_mean_per_alpha",
                "cv_corr_per_fold", "folds", "fold_trs"]:
        scores[key] = model[key]
    scores["version"] = eu.RESULTS_VERSION
    eu.save_pickle(scores, RESULTS_DIR / f"scores_{subject}_{name}.pkl")

    summary = eu.summarize_cc(scores["cc"])
    print(f"  test: mean CC {summary['mean CC']:.4f}, median {summary['median CC']:.4f}, "
          f"top 1% {summary['top 1% CC (99th pct)']:.4f}")


# Run every subject and embedding
def main():
    nontest_stories, test_stories = load_split()
    all_stories = nontest_stories + test_stories

    for subject, story_paths in eu.find_response_files(DATA_DIR).items():
        for name in EMBEDDINGS:
            if (RESULTS_DIR / f"scores_{subject}_{name}.pkl").exists() and not REFIT:
                print(f"{subject}, {name}: already done, skipping")
                continue
            print(f"=== {subject}, {name} ===")
            features = load_features(name, all_stories)
            fit_one(subject, name, features, story_paths, nontest_stories, test_stories)




if __name__ == "__main__":
    main()
