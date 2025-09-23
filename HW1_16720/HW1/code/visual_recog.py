import os, math, multiprocessing
from os.path import join
from copy import copy

import numpy as np
from PIL import Image
import sklearn

import visual_words
import scipy.spatial.distance


def get_feature_from_wordmap(opts, wordmap):
    '''
    Compute histogram of visual words.

    [input]
    * opts      : options
    * wordmap   : numpy.ndarray of shape (H,W)

    [output]
    * hist: numpy.ndarray of shape (K)
    '''

    K = opts.K
    # ----- TODO -----
    histogram, _ = np.histogram(wordmap, bins=np.arange(K+1))
    histogram = histogram.astype(np.float32) / np.sum(histogram)
    return histogram

# def get_feature_from_wordmap_SPM(opts, wordmap):
#     '''
#     Compute histogram of visual words using spatial pyramid matching.

#     [input]
#     * opts      : options
#     * wordmap   : numpy.ndarray of shape (H,W)

#     [output]
#     * hist_all: numpy.ndarray of shape (K*(4^L-1)/3)
#     '''
        
#     K = opts.K
#     L = opts.L
#     # ----- TODO -----
#     all_hist = []

#     for level in range(L + 1):
#         n_cells = 2**level
#         cell_size = wordmap.shape[0] // n_cells
#         weight = 2.0**(level - L - 1) if level != 0 and level != 1 else 2.0**(-L)
#         for i in range(n_cells):
#             for j in range(n_cells):
#                 cell = wordmap[i*cell_size:(i+1)*cell_size, j*cell_size:(j+1)*cell_size]
#                 hist = get_feature_from_wordmap(opts, cell)
#                 all_hist.append(hist * weight)

#     return np.concatenate(all_hist) / np.concatenate(all_hist).sum()

def get_feature_from_wordmap_SPM(opts, wordmap):
    """
    Spatial Pyramid Matching histogram (L1-normalized at the end).

    Returns:
        hist_all: np.ndarray of shape (K * (4^(L+1)-1) // 3,)
    """
    K = opts.K
    L = opts.L
    H, W = wordmap.shape

    # ---- build finest-level (l = L) histograms as counts (not normalized) ----
    n_finest = 2 ** L

    # Split indices evenly so we don't lose any pixels even if H,W not divisible
    row_splits = np.array_split(np.arange(H), n_finest)
    col_splits = np.array_split(np.arange(W), n_finest)

    # level_hists has shape (n_finest, n_finest, K)
    level_hists = np.zeros((n_finest, n_finest, K), dtype=np.float32)
    for i, rows in enumerate(row_splits):
        for j, cols in enumerate(col_splits):
            cell_vals = wordmap[np.ix_(rows, cols)].ravel()
            # wordmap values must be in [0, K-1]
            level_hists[i, j, :] = np.bincount(cell_vals, minlength=K).astype(np.float32)

    # ---- collect weighted histograms from all levels by aggregating upward ----
    all_levels = []
    n_cells = n_finest
    current = level_hists  # (n_cells, n_cells, K)

    for l in range(L, -1, -1):
        # weights per assignment:
        # layers 0 and 1 => 2^{-L}; others => 2^{l - L - 1}
        weight = (2.0 ** (-L)) if (l == 0 or l == 1) else (2.0 ** (l - L - 1))

        # append all cell histograms at this level
        # shape -> (n_cells*n_cells*K,) after weighting
        all_levels.append((current * weight).reshape(-1, K))

        # aggregate to next coarser level (unless we're at l=0)
        if l > 0:
            # sum 2x2 blocks: reshape then sum axes (1,3)
            # current shape: (n_cells, n_cells, K)
            assert n_cells % 2 == 0, "n_cells must be divisible by 2 during aggregation"
            current = current.reshape(n_cells // 2, 2, n_cells // 2, 2, K).sum(axis=(1, 3))
            n_cells //= 2

    # Concatenate all levels in order from coarse to fine (l=0..L)
    # We built from L down to 0; reverse to keep conventional order (0..L).
    all_levels = all_levels[::-1]  # list of arrays with shape (num_cells_at_level, K)
    hist_all = np.concatenate([h.reshape(-1) for h in all_levels], axis=0)

    # L1 normalize AFTER aggregation (as required)
    s = hist_all.sum()
    if s > 0:
        hist_all = hist_all / s

    return hist_all

def get_image_feature(opts, img_path, dictionary):
    '''
    Extracts the spatial pyramid matching feature.

    [input]
    * opts      : options
    * img_path  : path of image file to read
    * dictionary: numpy.ndarray of shape (K, 3F)


    [output]
    * feature: numpy.ndarray of shape (K)
    '''

    # ----- TODO -----
    image = Image.open(img_path)
    image = np.array(image) 
    image = image / 255.0
    wordmap = visual_words.get_visual_words(opts, image, dictionary)
    feature = get_feature_from_wordmap_SPM(opts, wordmap)
    return feature

def build_recognition_system(opts, n_worker=1):
    '''
    Creates a trained recognition system by generating training features from all training images.

    [input]
    * opts        : options
    * n_worker  : number of workers to process in parallel

    [saved]
    * features: numpy.ndarray of shape (N,M)
    * labels: numpy.ndarray of shape (N)
    * dictionary: numpy.ndarray of shape (K,3F)
    * SPM_layer_num: number of spatial pyramid layers
    '''

    data_dir = opts.data_dir
    out_dir = opts.out_dir
    SPM_layer_num = opts.L

    train_files = open(join(data_dir, 'train_files.txt')).read().splitlines()
    train_labels = np.loadtxt(join(data_dir, 'train_labels.txt'), np.int32)
    dictionary = np.load(join(out_dir, 'dictionary.npy'))

    # ----- TODO -----
    train_files = [os.path.join(data_dir, file) for file in train_files]
    with multiprocessing.Pool(n_worker) as pool:
        features = pool.starmap(get_image_feature, [(opts, file, dictionary) for file in train_files])

    features = np.array(features)

    ## example code snippet to save the learned system
    np.savez_compressed(join(out_dir, 'trained_system.npz'),
        features=features,
        labels=train_labels,
        dictionary=dictionary,
        SPM_layer_num=SPM_layer_num,
    )
    return

def distance_to_set(word_hist, histograms):
    '''
    Compute similarity between a histogram of visual words with all training image histograms.

    [input]
    * word_hist: numpy.ndarray of shape (K)
    * histograms: numpy.ndarray of shape (N,K)

    [output]
    * hist_dist: numpy.ndarray of shape (N)
    '''

    # ----- TODO -----
    hist_dist = 1 - np.sum(np.minimum(word_hist, histograms), axis=1)
    return hist_dist

def evaluate_recognition_system(opts, n_worker=1):
    '''
    Evaluates the recognition system for all test images and returns the confusion matrix.

    [input]
    * opts        : options
    * n_worker  : number of workers to process in parallel

    [output]
    * conf: numpy.ndarray of shape (8,8)
    * accuracy: accuracy of the evaluated system
    '''

    data_dir = opts.data_dir
    out_dir = opts.out_dir

    trained_system = np.load(join(out_dir, 'trained_system.npz'))
    dictionary = trained_system['dictionary']

    # using the stored options in the trained system instead of opts.py
    test_opts = copy(opts)
    test_opts.K = dictionary.shape[0]
    test_opts.L = trained_system['SPM_layer_num']

    test_files = open(join(data_dir, 'test_files.txt')).read().splitlines()
    test_labels = np.loadtxt(join(data_dir, 'test_labels.txt'), np.int32)

    # ----- TODO -----
    test_files = [os.path.join(data_dir, file) for file in test_files]
    trained_feats = trained_system['features']
    with multiprocessing.Pool(n_worker) as pool:
        features = pool.starmap(get_image_feature, [(test_opts, file, dictionary) for file in test_files])

    features = np.array(features)
    with multiprocessing.Pool(n_worker) as pool:
        dists = pool.starmap(distance_to_set, [(f, trained_feats) for f in features])

    dists = np.array(dists)
    argmin_idxs = np.argmin(dists, axis=1)
    trained_labels = trained_system['labels']
    prediction = trained_labels[argmin_idxs]

        # ---- Print relative paths of misclassified images for two classes ----
    # Indices where prediction != ground truth
    mis_idx = np.flatnonzero(test_labels != prediction)

    def first_n_rel_paths(category_id, n=4):
        # Filter misclassified indices that belong to the given true class
        idxs = [i for i in mis_idx if test_labels[i] == category_id]
        # Make paths relative to the dataset root (data_dir)
        paths = [os.path.relpath(test_files[i], start=data_dir) for i in idxs[:n]]
        return paths

    # Adjust these IDs if your label mapping differs
    LAUNDROMAT_ID = 4
    KITCHEN_ID    = 3

    laundromat_paths = first_n_rel_paths(LAUNDROMAT_ID, n=4)
    kitchen_paths    = first_n_rel_paths(KITCHEN_ID, n=4)

    print("Laundromat misclassified image paths (first 4):")
    if laundromat_paths:
        for p in laundromat_paths:
            print("  ", p)
    else:
        print("  (none)")

    print("Kitchen misclassified image paths (first 4):")
    if kitchen_paths:
        for p in kitchen_paths:
            print("  ", p)
    else:
        print("  (none)")
    # ----------------------------------------------------------------------


    conf = sklearn.metrics.confusion_matrix(test_labels, prediction) 
    accuracy = np.sum(np.diag(conf)) / np.sum(conf)
   
    return conf, accuracy
