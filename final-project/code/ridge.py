"""
Fits a ridge regression for every voxel, for each of the four embeddings.

Input:  the features made by data_processing.ipynb (in processed/) and the fMRI files (in data/)
Output: ridge_<subject>_<embedding>.pkl (the model) and scores_<subject>_<embedding>.pkl
        (its scores) in results folder
"""
import json
import pickle
import re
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
REFIT = True                      # True = redo models that already exist
MAX_GB = 20.0                     # rough memory limit, a memory request for SCF


# ---- Files ----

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


# Find every subject's fMRI files: {subject: {story: path}}
def find_response_files():
    paths = {}
    for npy in sorted(DATA_DIR.rglob("*.npy")):
        folder = str(npy.parent.relative_to(DATA_DIR))
        subject = "subject" if folder == "." else folder
        paths.setdefault(subject, {})[npy.stem] = npy
    return paths


# Load one story's fMRI responses (optionally only some voxels)
def load_response(path, cols=None):
    responses = np.load(path, mmap_mode="r")
    if cols is not None:
        responses = responses[:, cols]
    return np.nan_to_num(np.asarray(responses, dtype=np.float32), copy=False)


# Save results to a .pkl file
def save_pickle(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=4)


# ---- Correlation ----

# Correlation per voxel from running sums; a voxel that never changes gets 0
def safe_corr(n, sum_p, sum_pp, sum_y, sum_yy, sum_py):
    var_p = n * sum_pp - sum_p ** 2
    var_y = n * sum_yy - sum_y ** 2
    ok = (var_p > 1e-8 * n * sum_pp) & (var_y > 1e-8 * n * sum_yy)
    r = np.zeros(np.broadcast(var_p, var_y).shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        r[ok] = ((n * sum_py - sum_p * sum_y) / np.sqrt(var_p * var_y))[ok]
    return np.clip(r, -1.0, 1.0)


# Correlation between each column of the predictions and the same column of the responses
def column_corr(pred, Y):
    return safe_corr(len(Y), pred.sum(0), (pred * pred).sum(0), Y.sum(0), (Y * Y).sum(0), (pred * Y).sum(0))


# ---- Cross-validation folds ----

# "...part1", "...part2", "...part3" all become the same name
def story_group(story):
    return re.sub(r"part\d+$", "", story)


# Split stories into folds: whole stories, multi-part stories together, similar numbers of scans
def make_folds(stories, lengths):
    groups = {}
    for story in sorted(stories):
        groups.setdefault(story_group(story), []).append(story)
    names = sorted(groups)
    order = np.random.default_rng(SEED).permutation(len(names))
    folds = [[] for _ in range(N_FOLDS)]
    totals = np.zeros(N_FOLDS)
    for i in order:
        f = int(np.argmin(totals))            # add each group to the smallest fold so far
        folds[f].extend(groups[names[i]])
        totals[f] += sum(lengths[story] for story in groups[names[i]])
    return [sorted(fold) for fold in folds]


# ---- Ridge regression ----
# Ridge weights: W = (X'X + alpha I)^-1 X'Y. 
# Writing X'X = V diag(lam) V' turns this into
# W = V diag(1 / (lam + alpha)) V' X'Y, which only needs the small matrices X'X and X'Y.
# X'Y is a sum over stories, so the fMRI files can be read one story at a time.

# Eigendecomposition of X'X (uses torch if installed, it's faster on Windows)
def eigh(G):
    try:
        import torch
        lam, V = torch.linalg.eigh(torch.from_numpy(np.ascontiguousarray(G)))
        lam, V = lam.numpy(), V.numpy()
    except ImportError:
        lam, V = np.linalg.eigh(G)
    return np.clip(lam, 0, None), V


# X'X and the column sums of X, added up over the given stories
def gram(features, stories):
    n_feat = features[stories[0]].shape[1]
    G, column_sums = np.zeros((n_feat, n_feat)), np.zeros(n_feat)
    for story in stories:
        X = features[story].astype(np.float64)
        G += X.T @ X
        column_sums += X.sum(0)
    return G, column_sums


# THE ridge regression, we choose each voxel's penalty by cross-validation, 
# then refit on all stories
def fit_ridge_cv(features, story_paths, stories):
    stories = sorted(stories)
    lengths = {story: len(features[story]) for story in stories}
    folds = make_folds(stories, lengths)
    fold_of = {story: f for f, fold in enumerate(folds) for story in fold}

    # parts that only depend on the features: X'X for each fold and for all stories
    G_fold, sums_fold = zip(*[gram(features, fold) for fold in folds])
    G_all = sum(G_fold)
    fold_eig = []
    for f in range(N_FOLDS):
        lam, V = eigh(G_all - G_fold[f])                       # training part of fold f
        M = (V.T @ G_fold[f] @ V).astype(np.float32)           # held-out X'X
        u = (V.T @ sums_fold[f]).astype(np.float32)            # held-out column sums
        fold_eig.append((lam, V.astype(np.float32), M, u))
    lam_all, V_all = eigh(G_all)
    V_all = V_all.astype(np.float32)
    n_feat = G_all.shape[0]
    print(f"  {n_feat} features, {len(stories)} stories, {N_FOLDS} folds")

    # split the voxels into chunks so memory stays under about MAX_GB
    n_vox = np.load(story_paths[stories[0]], mmap_mode="r").shape[1]
    n_chunks = max(1, int(np.ceil((N_FOLDS + 5) * n_feat * 4 * n_vox / (MAX_GB * 1e9))))
    weights = np.zeros((n_feat, n_vox), dtype=np.float32)
    best_alpha = np.zeros(n_vox)
    cv_corr = np.zeros((len(ALPHAS), n_vox), dtype=np.float32)
    cv_corr_per_fold = np.zeros((N_FOLDS, n_vox), dtype=np.float32)

    for chunk in np.array_split(np.arange(n_vox), n_chunks):
        cols = slice(chunk[0], chunk[-1] + 1)
        k = len(chunk)

        # read the fMRI files once: X'Y and sums of Y for each fold
        XtY_fold = [np.zeros((n_feat, k), dtype=np.float32) for _ in range(N_FOLDS)]
        n, sum_y, sum_yy = np.zeros(N_FOLDS), np.zeros((N_FOLDS, k)), np.zeros((N_FOLDS, k))
        for story in stories:
            Y = load_response(story_paths[story], cols)
            f = fold_of[story]
            XtY_fold[f] += features[story].T @ Y
            n[f] += len(Y)
            sum_y[f] += Y.sum(0)
            sum_yy[f] += (Y.astype(np.float64) ** 2).sum(0)
        XtY_all = sum(XtY_fold)

        # score every penalty on every held-out fold
        corr_fold = np.zeros((N_FOLDS, len(ALPHAS), k))
        for f, (lam, V, M, u) in enumerate(fold_eig):
            q = V.T @ (XtY_all - XtY_fold[f])
            r = V.T @ XtY_fold[f]
            for ai, alpha in enumerate(ALPHAS):
                z = q * (1.0 / (lam + alpha)).astype(np.float32)[:, None]   # the weights for this penalty
                sum_py = (z * r).sum(0, dtype=np.float64)
                sum_p = (u @ z).astype(np.float64)
                sum_pp = ((M @ z) * z).sum(0, dtype=np.float64)
                corr_fold[f, ai] = safe_corr(n[f], sum_p, sum_pp, sum_y[f], sum_yy[f], sum_py)

        # each voxel keeps the penalty with the best average score
        mean_corr = corr_fold.mean(0)
        best = mean_corr.argmax(0)
        cv_corr[:, cols] = mean_corr
        best_alpha[cols] = ALPHAS[best]
        cv_corr_per_fold[:, cols] = corr_fold[:, best, np.arange(k)]

        # final weights, fit on all stories with each voxel's penalty
        VtXtY = V_all.T @ XtY_all
        for ai, alpha in enumerate(ALPHAS):
            idx = np.flatnonzero(best == ai)
            if len(idx):
                shrink = (1.0 / (lam_all + alpha)).astype(np.float32)
                weights[:, chunk[idx]] = V_all @ (shrink[:, None] * VtXtY[:, idx])

    return {
        "weights": weights,
        "alphas": best_alpha,
        "alpha_grid": ALPHAS,
        "cv_corr_best": cv_corr.max(0),               # CV score at each voxel's chosen penalty
        "cv_corr_mean_per_alpha": cv_corr.mean(1),     # mean over voxels, one value per penalty
        "cv_corr_per_fold": cv_corr_per_fold,          # each fold's score at the chosen penalty
        "folds": folds,
        "fold_trs": [int(sum(lengths[story] for story in fold)) for fold in folds],
        "train_stories": stories,
    }


# ---- Scoring on the test stories ----

# Predict the test stories and correlate with the real responses, per voxel
def predict_and_score(weights, features, story_paths, test_stories, n_null_voxels=2000):
    n_vox = weights.shape[1]
    null_voxels = np.sort(np.random.default_rng(SEED).choice(n_vox, size=min(n_null_voxels, n_vox), replace=False))
    preds, responses, story_cc, null_data = [], [], {}, {}
    sums = [0, np.zeros(n_vox), np.zeros(n_vox), np.zeros(n_vox), np.zeros(n_vox), np.zeros(n_vox)]
    for story in sorted(test_stories):
        Y = load_response(story_paths[story])
        pred = features[story] @ weights
        # build up the overall correlation one story at a time, to save memory
        for i, value in enumerate([len(Y), pred.sum(0), (pred * pred).sum(0), Y.sum(0), (Y * Y).sum(0), (pred * Y).sum(0)]):
            sums[i] = sums[i] + value
        story_cc[story] = column_corr(pred, Y).astype(np.float32)
        null_data[story] = (pred[:, null_voxels].copy(), Y[:, null_voxels].copy())  # kept for the chance test
    return {"cc": safe_corr(*sums).astype(np.float32), "story_cc": story_cc,
            "null_data": null_data, "null_voxels": null_voxels}


# What correlations look like by chance: shuffle the predictions in blocks of time
def block_permutation_null(null_data, n_perm=200, block=10):
    rng = np.random.default_rng(SEED)
    stories = sorted(null_data)
    Y = np.vstack([null_data[story][1] for story in stories])
    null = []
    for _ in range(n_perm):
        shuffled = []
        for story in stories:
            pred = null_data[story][0]
            blocks = [pred[i:i + block] for i in range(0, len(pred), block)]
            shuffled.append(np.vstack([blocks[j] for j in rng.permutation(len(blocks))]))
        null.append(column_corr(np.vstack(shuffled), Y))
    return np.concatenate(null)


# ---- Running it ----

# Fit one model: choose penalties, test it, save it
def fit_one(subject, name, features, story_paths, nontest_stories, test_stories):
    # Choose each voxel's penalty with cross-validation, then refit on all 80 non-test stories
    #    run the ridge and save results
    model = fit_ridge_cv(features, story_paths, nontest_stories)
    save_pickle(model, RESULTS_DIR / f"ridge_{subject}_{name}.pkl")

    # Predict the test stories (the only time they are used) and score each voxel
    scores = predict_and_score(model["weights"], features, story_paths, test_stories)
    scores["null_cc"] = block_permutation_null(scores.pop("null_data"))

    # Keep the cross-validation results too, for our later notebook, cross_validation.ipynb
    for key in ["alphas", "alpha_grid", "cv_corr_best", "cv_corr_mean_per_alpha",
                "cv_corr_per_fold", "folds", "fold_trs"]:
        scores[key] = model[key]
    scores["version"] = RESULTS_VERSION
    save_pickle(scores, RESULTS_DIR / f"scores_{subject}_{name}.pkl")

    cc = scores["cc"]
    print(f"  test: mean CC {np.mean(cc):.4f}, median {np.median(cc):.4f}, "
          f"top 1% {np.percentile(cc, 99):.4f}")


# Run every subject and embedding
def main():
    nontest_stories, test_stories = load_split()
    all_stories = nontest_stories + test_stories

    for subject, story_paths in find_response_files().items():
        for name in EMBEDDINGS:
            if (RESULTS_DIR / f"scores_{subject}_{name}.pkl").exists() and not REFIT:
                print(f"{subject}, {name}: already done, skipping")
                continue
            print(f"=== {subject}, {name} ===")
            features = load_features(name, all_stories)
            fit_one(subject, name, features, story_paths, nontest_stories, test_stories)


if __name__ == "__main__":
    main()
