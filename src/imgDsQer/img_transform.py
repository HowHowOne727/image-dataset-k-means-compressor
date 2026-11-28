import numpy as np

def pixel_shuffle(img: np.ndarray[tuple[int, int, int]], r: int):
    """`img (h, w, c) -> (h*r, w*r, c/(r*r))`, channel last."""
    h, w, c = img.shape
    if c % (r * r) != 0:
        raise ValueError("")
    return img.reshape(h, w, r, r, c // r // r).transpose(0, 2, 1, 3, 4).reshape(h*r, w*r, c // r // r)

def pixel_unshuffle(img: np.ndarray[tuple[int, int, int]], r: int):
    """`img (h, w, c) -> (h/r, w/r, c*r*r)/`, channel last."""
    h, w, c = img.shape
    if h % r != 0 or w % r != 0:
        raise ValueError("")
    return img.reshape(h//r, r, w//r, r, c).transpose(0, 2, 1, 3, 4).reshape(h//r, w//r, r*r*c)
