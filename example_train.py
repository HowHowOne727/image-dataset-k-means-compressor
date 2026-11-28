from src.imgDsQer.trainers import KMeansTrainConfig, KMeansTrainer
import numba

if __name__ == "__main__":
    numba.set_num_threads(1)

    # a quick config to test
    config = KMeansTrainConfig(
        catagories=64,
        init_batch_size=128,
        train_batch_size=2048,
        valid_batch_size=16384,
        n_init=1,
        train_steps=400,
        valid_steps=10,
        layers=32,
        alpha0=0.1,
        train_parquet_path="data\\example_datas.parquet",
        output_dir="data\\example_output\\"
    )

    trainer = KMeansTrainer(config)
    trainer.train()