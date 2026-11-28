from src.imgDsQer.trainers import KMeansTrainConfig, KMeansTrainer
import numba

if __name__ == "__main__":
    numba.set_num_threads(8)

    config = KMeansTrainConfig(
        catagories=256,
        init_batch_size=8192,
        train_batch_size=4096,
        valid_batch_size=262144,
        n_init=2,
        train_steps=200,
        layers=16,
        train_parquet_path="data\\example_datas.parquet",
        output_dir="data\\example_output\\"
    )

    trainer = KMeansTrainer(config)
    trainer.train()