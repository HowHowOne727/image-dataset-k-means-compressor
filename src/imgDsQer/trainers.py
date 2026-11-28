from dataclasses import dataclass, field
from typing import Callable
import math

from PIL import Image

from .data_process import RawImageLoader, Img2VecDataloader
from .k_means import KMeansStack

@dataclass
class KMeansTrainConfig:
    # k-means
    img2vec_side_len: int = field(default=8)
    init_batch_size: int = field(default=32768)     # batch size used when initializing
    train_batch_size: int = field(default=32768)    # batch size used when training
    valid_batch_size: int = field(default=131072)   # batch size used when validing, this won't affect the result.
    catagories: int = field(default=256)    # all layers share the same number of catagories
    layers: int = field(default=16)         # layers for residual k-meanses
    n_init: int = field(default=4)
    train_steps: int = field(default=500)
    valid_steps: int = field(default=50)
    alpha0: float = field(default=0.5)

    # data
    train_parquet_path: str = field(default="path\\to\\training\\parquet\\path.parquet")
    output_dir: str = field(default="path\\to\\output\\dir")
    shuffle_buffer_size: int = field(default=500000)
    image_channels: int = field(default=3)  # the image channels in your dataset

    def __post_init__(self):
        self.d_vector = self.image_channels * self.img2vec_side_len * self.img2vec_side_len


class KMeansTrainer:
    def __init__(
        self,
        config: KMeansTrainConfig,
        img_processor: Callable[[Image.Image], Image.Image] = lambda x : x
    ) -> None:
        self.config = config
        # datas
        self.raw_img_loader = RawImageLoader(config.train_parquet_path)
        self.dataloader = Img2VecDataloader(
            raw_img_loader=self.raw_img_loader,
            buffer_size=config.shuffle_buffer_size,
            img2vec_side_len=config.img2vec_side_len,
            batch_size=config.init_batch_size,
            img_processor=img_processor
        )

        self.k_means_stack = KMeansStack(config.catagories, config.d_vector, config.n_init)

    def alpha_getter(self, step: int) -> float:
        return self.config.alpha0 * (0.1 + 0.9 * 0.5 * (math.cos(step * math.pi / self.config.train_steps) + 1))

    def train(self):
        def datas():
            while True:
                yield self.dataloader.get()
        def valid_datas():
            i = 0
            for data in self.dataloader.iter_once():
                yield data
                i += 1
                if i >= self.config.valid_steps:
                    break

        for l in range(self.config.layers):
            print(f"Training layer {l}")

            #print("initializing")
            self.dataloader.set_batch_size(self.config.init_batch_size)
            self.k_means_stack.init_layer(datas())
            
            #print("training")
            self.dataloader.set_batch_size(self.config.train_batch_size)
            self.k_means_stack.train_layer(datas(), self.config.train_steps, self.alpha_getter)

            #print("validing")
            self.dataloader.set_batch_size(self.config.valid_batch_size)
            self.k_means_stack.valid_layer(valid_datas())