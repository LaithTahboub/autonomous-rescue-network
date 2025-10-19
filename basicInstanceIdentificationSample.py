import torch
import torchreid
from torchreid.reid.utils import FeatureExtractor
import numpy as np


#model set up stuff
extractor = FeatureExtractor(
    model_name='osnet_x1_0',
    model_path='osnet_x1_0_ms_m_d_c.pth.tar',
    device='cuda' if torch.cuda.is_available() else 'cpu'
)
#extract features from images
feats = extractor([
    'testingMedia/saddoumi1.png',
    'testingMedia/saddoumi2.png',
    'testingMedia/saddoumi3.png'
])

def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

# this gets us 3 arrays (we have 3 images) of size 512, so we have 512 features
Z = l2n(np.array(feats))
print(Z)
print(Z.shape)
# q is 1x512
# G is 1x512
q, G, R = Z[0], Z[1], Z[2]

# cosine similarity
# dot product equals 2x2 -> the number of images x 
#gives us similarity between images.
sims = (q @ G.T).ravel()
print(sims)