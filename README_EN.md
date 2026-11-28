## [繁體中文](README.md) | [English](README_EN.md)
(The Chinese version, `README.md`, was written by me personally; the English version, `README_EN.md`, was produced with the help of translation software.)

# image-dataset-k-means-compressor
The goal of this project is to compress an entire image dataset, and it also serves as my personal practice project.

## Implementation
It uses `pixel_unshuffle`, implemented in `img_transform.py`, to split images into many square patches and convert them into vectors. Inspired by the concept of RQ-VAE (although deep learning is not used yet), these vectors are treated as targets, and multiple layers of k-means learn the residuals of the targets.

`Img2VecDataloader` in `data_process.py` can read an image dataset stored in a single parquet file and read it in a streaming fashion. It uses a `ShuffleBuffer` to add a bit of randomness to the streaming reads.

`k_means.py` implements k-means using numpy and numba. The k-means here is mini-batch k-means, which works with the streaming dataset to avoid running out of memory. There is also a `KMeansStack`, which provides a wrapper for hierarchical k-means along with the training logic.

## TODO
- A way to save/load k-means training results to disk
- A way to convert vectorized images back into images
- A way to visualize the before and after compression
- Consider replacing mini-batch k-means with e-means or a similar method