## [繁體中文](README.md) | [English](README_EN.md)
(中文版的 `README.md` 由本人親自撰寫，英文版 `README_EN.md` 使用翻譯軟體協助翻譯)

# image-dataset-k-means-compressor
這個專案目的是要壓縮一整個圖片資料集，以及作為我個人的練習項目以及學習歷程。

## 實現方式
使用在 `img_transform.py` 中所實現的 `pixel_unshuffle` 將圖片切成許多正方形區塊，轉換成向量，受到 RQ-VAE 的概念啟發(不過目前還沒有用到深度學習)，將這些向量作為目標，讓多層的 k-means 去學習到目標的殘差

在 `data_process.py` 中的 `Img2VecDataloader` ，能夠讀取以一個 parquet 檔案所存放的圖片資料集，並且以串流的形式讀取，使用了 `ShuffleBuffer` ，提供串流讀取一點隨機性

在 `k_means.py` 中使用 numpy 以及 numba 實作了 k-means。這裡的 k-means 是 mini-batch k-means，配合串流讀取的資料集，以避免記憶體不夠的問題。以及有個 `KMeansStack` ，提供階層式的 k-means 的包裝以及訓練邏輯

## TODO
- 將 k-means 訓練結果儲存/讀取到硬碟中的方式
- 將轉換成向量的圖片轉回圖片的方式
- 能視覺化展示壓縮前以及壓縮後的方式
- 考慮將 mini-batch k-means 換成 e-means、或是相似的方法