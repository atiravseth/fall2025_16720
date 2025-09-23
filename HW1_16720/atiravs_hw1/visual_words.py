import os, multiprocessing
from os.path import join, isfile

import numpy as np
from PIL import Image
import scipy.ndimage
import skimage.color
from sklearn.cluster import KMeans
import scipy.spatial.distance
import scipy.spatial.distance



def extract_filter_responses(opts, img):

    # Extracts the filter responses for the given image.
    # [input]
    
    #gaussian

    #lap of gaussian

    #derivative of gaussian in x direction

    #derivative of gaussian in y direction
    
    # * opts    : options
    # * img    : numpy.ndarray of shape (H,W) or (H,W,3)
    # [output]
    # * filter_responses: numpy.ndarray of shape (H,W,3F)

    # filter_responses = np.concatenate([
    #     img_gaussian,
    #     img_lap,
    #     img_dog_x,
    #     img_dog_y
    # ], axis=-1)

    filter_scales = opts.filter_scales

    # ----- TODO -----
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)

    if img.dtype.kind != 'f':
        img = img.astype(np.float32)

    H, W, C = img.shape
    
    lab_img = skimage.color.rgb2lab(img)
    gauss_c = np.zeros((H, W, C))
    lap_c = np.zeros((H, W, C))
    dog_x_c = np.zeros((H, W, C))
    dog_y_c = np.zeros((H, W, C))

    filter_responses = []

    for i, scale in enumerate(filter_scales):
        for j in range(C):
            gauss_c[:, :, j] = scipy.ndimage.gaussian_filter(lab_img[:, :, j], scale)
            lap_c[:, :, j] = scipy.ndimage.gaussian_laplace(lab_img[:, :, j], scale)
            dog_x_c[:, :, j] = scipy.ndimage.gaussian_filter(lab_img[:, :, j], scale, order=(0, 1))
            dog_y_c[:, :, j] = scipy.ndimage.gaussian_filter(lab_img[:, :, j], scale, order=(1, 0))

        filter_responses.append(np.concatenate([
            gauss_c,
            lap_c,
            dog_x_c,
            dog_y_c
        ], axis=-1))

    filter_responses = np.concatenate(filter_responses, axis=-1)

    return filter_responses


def compute_dictionary_one_image(args):
    '''
    Extracts a random subset of filter responses of an image and save it to disk
    This is a worker function called by compute_dictionary

    Your are free to make your own interface based on how you implement compute_dictionary
    '''

    # ----- TODO -----
    opts = args.get('opts')
    image_path = args.get('image_path')
    num_features = opts.alpha
    image_path = os.path.join(opts.data_dir, image_path)
    image = Image.open(image_path)
    image = np.asarray(image, dtype=np.float32) * (1 / 255.0)

    responses = extract_filter_responses(opts, image)
    H, W, F = responses.shape
    responses_flat = responses.reshape(-1, F)
    idxs = np.random.choice(responses_flat.shape[0], size=num_features, replace=False)
    selected_responses = responses_flat[idxs]

    os.makedirs(opts.feat_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(image_path))[0] 
    out_path = join(opts.feat_dir, f"features_{base}.npy")
    np.save(out_path, selected_responses)

    return

def compute_dictionary(opts, n_worker=1):
    '''
    Creates the dictionary of visual words by clustering using k-means.

    [input]
    * opts         : options
    * n_worker     : number of workers to process in parallel
    
    [saved]
    * dictionary : numpy.ndarray of shape (K,3F)
    '''

    data_dir = opts.data_dir
    feat_dir = opts.feat_dir
    out_dir = opts.out_dir
    K = opts.K

    train_files = open(join(data_dir, 'train_files.txt')).read().splitlines()
    # ----- TODO -----
    args_list = [{'opts': opts, 'image_path': join(data_dir, file), 'feat_dir': feat_dir} for file in train_files]

    with multiprocessing.Pool(n_worker) as pool:
        pool.map(compute_dictionary_one_image, args_list)

    data_file_names = os.listdir(feat_dir)
    resp = []

    for file_name in data_file_names:
        file_path = join(feat_dir, file_name)
        features = np.load(file_path)
        resp.append(features)

    resp = np.concatenate(resp, axis=0)

    KM = KMeans(n_clusters=K, random_state=0).fit(resp)
    dictionary = KM.cluster_centers_

    ## example code snippet to save the dictionary
    np.save(join(out_dir, 'dictionary.npy'), dictionary)

def get_visual_words(opts, img, dictionary):
    '''
    Compute visual words mapping for the given img using the dictionary of visual words.

    [input]
    * opts    : options
    * img    : numpy.ndarray of shape (H,W) or (H,W,3)
    
    [output]
    * wordmap: numpy.ndarray of shape (H,W)
    '''
    
    # ----- TODO -----
    resp = extract_filter_responses(opts, img)
    responses_flat = resp.reshape(-1, resp.shape[-1])
    wordmap = np.argmin(scipy.spatial.distance.cdist(responses_flat, dictionary), axis=1)
    wordmap = wordmap.reshape(img.shape[:2])
    return wordmap