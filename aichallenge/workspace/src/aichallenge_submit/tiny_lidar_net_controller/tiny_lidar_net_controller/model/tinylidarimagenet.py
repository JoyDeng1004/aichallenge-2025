import numpy as np

def relu(x):
    return np.maximum(0, x)

def conv1d(x, w, b, stride=1):
    # x: (C_in, L_in)
    # w: (C_out, C_in, K)
    # b: (C_out,)
    c_out, c_in, k = w.shape
    l_in = x.shape[1]
    l_out = (l_in - k) // stride + 1
    
    # Optimized im2col-like implementation for 1D
    shape = (c_in, k, l_out)
    strides = (x.strides[0], x.strides[1], x.strides[1] * stride)
    x_col = np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)
    
    # (C_out, C_in, K) dot (C_in, K, L_out) -> (C_out, L_out)
    out = np.tensordot(w, x_col, axes=[(1, 2), (0, 1)])
    
    if b is not None:
        out += b.reshape(-1, 1)
    return out

def linear(x, w, b):
    return x @ w.T + b

class TinyLidarImageNetNp:
    def __init__(self, input_dim=1080, output_dim=2):
        self.params = {}

    def __call__(self, x):
        # x shape: (Batch, 4, 1080)
        # Remove batch dim for processing if 1
        if x.shape[0] == 1:
            x = x[0]

        # Conv Layers
        x = relu(conv1d(x, self.params['conv1_weight'], self.params['conv1_bias'], stride=4))
        x = relu(conv1d(x, self.params['conv2_weight'], self.params['conv2_bias'], stride=4))
        x = relu(conv1d(x, self.params['conv3_weight'], self.params['conv3_bias'], stride=2))
        x = relu(conv1d(x, self.params['conv4_weight'], self.params['conv4_bias'], stride=1))
        x = relu(conv1d(x, self.params['conv5_weight'], self.params['conv5_bias'], stride=1))

        # Flatten
        x = x.flatten()

        # FC Layers
        x = relu(linear(x, self.params['fc1_weight'], self.params['fc1_bias']))
        x = relu(linear(x, self.params['fc2_weight'], self.params['fc2_bias']))
        x = relu(linear(x, self.params['fc3_weight'], self.params['fc3_bias']))
        
        # Output
        x = np.tanh(linear(x, self.params['fc4_weight'], self.params['fc4_bias']))
        
        return x