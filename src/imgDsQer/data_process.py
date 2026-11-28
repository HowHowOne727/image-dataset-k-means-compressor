import os
from io import BytesIO
from typing import Iterator, Callable
import random

import numpy as np
from PIL import Image
import pyarrow
import pyarrow.parquet

from .img_transform import pixel_unshuffle

class ShuffleBuffer[T]:
    def __init__(self, capable: int) -> None:
        self.capable = capable
        self.size = 0
        self._idx: list[int] = [i for i in range(capable)]
        self._data: list[T | None] = [None for _ in range(capable)]

    def __len__(self) -> int:
        return self.size

    def full(self) -> bool:
        return self.size == self.capable
    
    def push(self, item: T) -> bool:
        if self.size >= self.capable:
            return False
        i = random.randint(self.size, self.capable - 1)
        self._idx[i], self._idx[self.size] = self._idx[self.size], self._idx[i]
        self._data[self._idx[self.size]] = item
        self.size += 1
        return True

    def get(self) -> T | None:
        if self.size <= 0:
            return None
        i = random.randint(0, self.size - 1)
        self.size -= 1
        self._idx[i], self._idx[self.size] = self._idx[self.size], self._idx[i]
        return self._data[self._idx[self.size]]

class RawImageLoader:
    def __init__(self, parquet_path: str) -> None:
        self.parquet_path = parquet_path
        if not os.path.exists(parquet_path):
            raise ValueError(f"cannot find a parquet file in {parquet_path}")
        self.parquet_file = pyarrow.parquet.ParquetFile(parquet_path)

    def iter(self, infinite_iter: bool = False) -> Iterator[Image.Image]:
        while True:
            for batch in self.parquet_file.iter_batches(64, columns=["image"]):
                for img_bytes in batch["image"].to_pylist():
                    if not isinstance(img_bytes, bytes):
                        continue
                    with Image.open(BytesIO(img_bytes)) as img:
                        yield img.copy()
            if not infinite_iter:
                return


class Img2VecDataloader:
    def __init__(
        self,
        raw_img_loader: RawImageLoader,
        buffer_size: int,
        img2vec_side_len: int,
        batch_size: int,
        img_processor: Callable[[Image.Image], Image.Image] = lambda x : x
    ) -> None:
        """
        note that `buffer_size` and `batch_size` are for vectored data, not images.
        """
        self.raw_img_loader = raw_img_loader
        self._raw_img_iter = self.raw_img_loader.iter(infinite_iter=True)
        self._buffer: ShuffleBuffer[np.ndarray[tuple[int]]] = ShuffleBuffer(buffer_size)
        self._ratio = img2vec_side_len
        self.set_batch_size(batch_size)
        self.img_processor = img_processor
        self.d_vec = 3 * img2vec_side_len * img2vec_side_len
        self._pre_buffer: list[np.ndarray[tuple[int]]] = []  # used to store new loaded vectors but haven't push to the shuffle buffer
        self._fill_buffer()

    def _fill_buffer(self):
        while not self._buffer.full():
            if not self._pre_buffer:
                self._img2vec(next(self._raw_img_iter), self._pre_buffer)
            self._buffer.push(self._pre_buffer.pop())

    def _img2vec(self, img: Image.Image, push_buffer: list):
        img = self.img_processor(img)
        np_img = np.array(img).astype(np.float32)
        np_img = pixel_unshuffle(np_img, self._ratio) / 255.0   # [0, 255] -> [0.0, 1.0]
        vecs = np_img.reshape(np_img.shape[0] * np_img.shape[1], np_img.shape[2])
        for i in range(len(vecs)):
            push_buffer.append(vecs[i])

    def set_batch_size(self, batch_size: int):
        """ Set the batch size dynamically. """
        if batch_size <= 0:
            raise ValueError("Batch size should equal or greater than 1.")
        self._batch_size = batch_size

    def get(self) -> np.ndarray[tuple[int, int], np.dtype[np.float32]]:
        """return one batch"""
        batch = np.empty((self._batch_size, self.d_vec), dtype=np.float32)
        i = 0
        while i < self._batch_size:
            v = self._buffer.get()
            if v is not None:
                batch[i] = v
                i += 1
            self._fill_buffer()
        return batch

    def iter_once(self) -> Iterator[np.ndarray[tuple[int, int], np.dtype[np.float32]]]:
        vec_buffer = []
        for img in self.raw_img_loader.iter(infinite_iter=False):
            self._img2vec(img, vec_buffer)
            while len(vec_buffer) >= self._batch_size:
                yield np.stack(vec_buffer[len(vec_buffer) - self._batch_size : ], axis=0)
                for _ in range(self._batch_size):
                    vec_buffer.pop()
        while vec_buffer:
            curr_batch_size = min(self._batch_size, len(vec_buffer))
            yield np.stack(vec_buffer[len(vec_buffer) - curr_batch_size : ], axis=0)
            for _ in range(curr_batch_size):
                vec_buffer.pop()