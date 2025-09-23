from os.path import join

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import util
import visual_words
import visual_recog
from opts import get_opts

opts = get_opts()

img_path = join(opts.data_dir, 'kitchen/sun_aasmevtpkslccptd.jpg')
img = Image.open(img_path)
img = np.array(img).astype(np.float32)/255 #normalize values from 0 to 1
# filter_responses = visual_words.extract_filter_responses(opts, img)
# util.display_filter_responses(opts, filter_responses)

print(img.shape)