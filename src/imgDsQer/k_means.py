import numpy as np
import numba
from typing import Iterable, Callable

class KMeans:
    def __init__(
        self,
        categories: int,
        d_vector: int
    ) -> None:
        self.categories = categories
        self.d_vector = d_vector
        self.vec: np.ndarray[tuple[int, int], np.dtype[np.float32]] = np.zeros((categories, d_vector), dtype=np.float32)
        self._vec_squared = np.zeros((categories), dtype=np.float64)    # cache for calculating distances
        self._inited_steps = 0

        # ema training parameters
        self.ema_vec = np.zeros((categories, d_vector), dtype=np.float64)
        self.ema_vec_cnt = np.full((categories), 1e-10, dtype=np.float64)

    def _estimate_ema_vec (self, idx: int):
        """here assume that new inited vector will have the average usage rate amount all other vectors"""
        self.ema_vec_cnt[idx] = (np.sum(self.ema_vec_cnt) - self.ema_vec_cnt[idx]) / (self.categories - 1)
        self.ema_vec[idx] = self.vec[idx] * self.ema_vec_cnt[idx]

    def init_vec_step(self, data: np.ndarray[tuple[int, int]]) -> bool:
        """
        should call this \"categories\" times or until this return False.\n
        """
        if self._inited_steps >= self.categories:
            return False
        if data.shape[1] != self.d_vector:
            raise ValueError("")

        curr_idx = self._inited_steps
        self._inited_steps += 1

        k_meanspp_init_step(
            data=data,
            vec=self.vec,
            vec_squared=self._vec_squared,
            curr_idx=curr_idx,
            reset_mode=False,
            rand_seed=np.random.randint(0, 2**31-1)
        )
        self._estimate_ema_vec (curr_idx)
        return True

    def reset_vec(self, data: np.ndarray[tuple[int, int]], curr_idx: int) -> None:
        if data.shape[1] != self.d_vector:
            raise ValueError("")
        if curr_idx < 0 or curr_idx >= self.categories:
            raise ValueError(f"curr_idx should be [0, {self.categories}), got {curr_idx}")
        
        k_meanspp_init_step(
            data=data,
            vec=self.vec,
            vec_squared=self._vec_squared,
            curr_idx=curr_idx,
            reset_mode=True,
            rand_seed=np.random.randint(0, 2**31-1)
        )
        self._estimate_ema_vec (curr_idx)

    def train_step(self, data: np.ndarray[tuple[int, int]], gamma: float) -> None:
        """ `gamma` should be [0, 1], gamma = 1 means no updating """
        assert gamma <= 1 and gamma >= 0, f"gamma should be [0, 1], got {gamma}"
        self.vec = k_means_step(
            data=data,
            vec=self.vec,
            vec_squared=self._vec_squared,
            ema_vec=self.ema_vec,
            ema_vec_cnt=self.ema_vec_cnt,
            gamma=gamma
        )
        self._vec_squared = square_sum(self.vec)

    def predict(self, x: np.ndarray | list[np.ndarray]):
        if isinstance(x, list):
            x = np.stack(x, axis=0)
        if len(x.shape) == 1:
            x = x.reshape(1, x.shape[0])
        if len(x.shape) != 2:
            raise ValueError("")
        if x.shape[1] != self.d_vector:
            raise ValueError("x dimension does not match the k-means vector dimension.")
        # now the shape of x should be (b, d_vector), where b is the number of vectors to predict
        predicted_idx = k_means_predict(x, self.vec, self._vec_squared)
        return predicted_idx

class KMeansStack:
    def __init__(
        self,
        categories: int,
        d_vector: int,
    ) -> None:
        self.categories = categories
        self.d_vector = d_vector
        self.k_means: list[KMeans] = []

    def fit_data(self, data: np.ndarray[tuple[int, int]], include_latest_layer: bool = True):
        curr_target = data
        result = np.zeros_like(data, dtype=np.float32)
        for i in range(len(self.k_means) - int(not include_latest_layer)):
            idx = self.k_means[i].predict(curr_target)
            curr_res = self.k_means[i].vec[idx]
            result += curr_res
            curr_target = data - result
        return result

    def get_curr_target(self, data: np.ndarray[tuple[int, int]]):
        return data - self.fit_data(data, False)

    def create_next_layer(self):
        self.k_means.append(KMeans(self.categories, self.d_vector))

    def init_layer_step(self, data: np.ndarray[tuple[int, int]]) -> bool:
        """ return False if the layer initialization is complete """
        target = self.get_curr_target(data)
        return self.k_means[-1].init_vec_step(target)

    def train_layer_step(self, data: np.ndarray[tuple[int, int]], alpha: float) -> None:
        target = self.get_curr_target(data)
        self.k_means[-1].train_step(target, 1 - alpha)

    def init_layer(self, datas: Iterable[np.ndarray[tuple[int, int]]]):
        """ init `n_init` of `KMeans` """
        self.create_next_layer()
        data_iter = iter(datas)
        for s in range(self.categories):
            try:
                data = next(data_iter)
            except StopIteration:   # reset iterator
                data_iter = iter(datas)
                data = next(data_iter)
            self.init_layer_step(data)
            print(f"\033[2K\r{s+1}/{self.categories}", end='')
        print("")

    def train_layer(self, datas: Iterable[np.ndarray[tuple[int, int]]], steps: int, alpha_getter: Callable[[int], float]):
        """
        Args:
            alpha_getter:
                `alpha_getter(curr_step: int) -> float` should returns the alpha by the given step.\n
                alpha: the greater the faster the update will be.
        """
        data_iter = iter(datas)
        for s in range(steps):
            print(f"\033[2K\rsteps: {s+1} / {steps}", end='')
            try:
                data = next(data_iter)
            except StopIteration:
                data_iter = iter(datas)
                data = next(data_iter)
            self.train_layer_step(data, alpha_getter(s))
        print("")


@numba.njit
def weighted_sample(prob: np.ndarray[tuple[int]]):
    """`sum(prob)` should be 1"""
    randp = np.random.random()
    curr_sum = 0.0
    for i in range(len(prob)):
        curr_sum += prob[i]
        if curr_sum > randp:
            return i
    return len(prob) - 1

@numba.njit(parallel=True)
def square_sum(x: np.ndarray[tuple[int, int]]) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    n, d = x.shape
    res = np.zeros((n), dtype=np.float64)
    for i in numba.prange(n):
        for j in range(d):
            res[i] += float(x[i, j]) ** 2
    return res

@numba.njit(parallel=True)
def k_meanspp_init_step(
    data: np.ndarray[tuple[int, int]],
    vec: np.ndarray[tuple[int, int]],
    vec_squared: np.ndarray[tuple[int], np.dtype[np.float64]],
    curr_idx: int,
    reset_mode: bool,
    rand_seed: int
) -> None:
    """k-means++ initialization step, this will inplace update `vec_squared`"""
    n, d = data.shape
    c, d = vec.shape
    np.random.seed(rand_seed)

    data_squared = square_sum(data)
    nearest_dis_squared = np.full((n), np.inf, dtype=np.float64)
    num_cnted_vec = c if reset_mode else curr_idx

    if num_cnted_vec == 0:
        vec[curr_idx] = data[np.random.randint(0, n)]
        vec_squared[curr_idx] = 0
        for k in range(d):
            vec_squared[curr_idx] += float(vec[curr_idx, k]) ** 2
        return

    for i in numba.prange(n):
        for j in range(num_cnted_vec):
            if j == curr_idx:
                continue
            dis = data_squared[i] + vec_squared[j]
            for k in range(d):
                dis -= 2.0 * data[i, k] * vec[j, k]
            dis = max(dis, 0.0)
            nearest_dis_squared[i] = min(nearest_dis_squared[i], dis)

    chosen_idx = weighted_sample(nearest_dis_squared / np.sum(nearest_dis_squared))
    vec[curr_idx] = data[chosen_idx]
    vec_squared[curr_idx] = 0
    for i in range(d):
        vec_squared[curr_idx] += float(vec[curr_idx, i]) ** 2

@numba.njit(parallel=True)
def k_means_step(
    data: np.ndarray[tuple[int, int]],
    vec: np.ndarray[tuple[int, int], np.dtype[np.float32]],
    vec_squared: np.ndarray[tuple[int], np.dtype[np.float64]],
    ema_vec: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    ema_vec_cnt: np.ndarray[tuple[int], np.dtype[np.float64]],
    gamma: float
) -> np.ndarray[tuple[int, int], np.dtype[np.float32]]:
    """ this will inplace update `ema_vec` and `ema_vec_cnt` """
    n = data.shape[0]
    d = data.shape[1]
    c = vec.shape[0]

    min_idx = k_means_predict(data, vec, vec_squared)

    new_vec_cnt = np.zeros((c), dtype=np.float64)
    new_vec = np.zeros((c, d), dtype=np.float64)
    for i in range(n):
        new_vec_cnt[min_idx[i]] += 1
        new_vec[min_idx[i]] += data[i]

    for i in numba.prange(c):
        ema_vec_cnt[i] *= gamma
        ema_vec_cnt[i] += (1 - gamma) * new_vec_cnt[i]

        ema_vec[i] *= gamma
        ema_vec[i] += (1 - gamma) * new_vec[i]

    for i in numba.prange(c):
        for k in range(d):
            new_vec[i][k] = ema_vec[i][k] / ema_vec_cnt[i]  # directly use new_vec to reduce one allocation

    return new_vec.astype(np.float32)

@numba.njit(parallel=True)
def k_means_predict(
    x: np.ndarray[tuple[int, int]],
    vec: np.ndarray[tuple[int, int]],
    vec_squared: np.ndarray[tuple[int], np.dtype[np.float64]]
) -> np.ndarray[tuple[int], np.dtype[np.int32]]:
    b, d = x.shape
    c, d = vec.shape

    x_squared = square_sum(x)
    min_idx = np.zeros((b), np.int32)
    for i in numba.prange(b):
        min_val = np.inf
        for j in range(c):
            curr_dis = vec_squared[j] + x_squared[i]
            for k in range(d):
                curr_dis -= 2.0 * vec[j, k] * x[i, k]
            curr_dis = max(curr_dis, 0.0)
            if (curr_dis < min_val):
                min_val = curr_dis
                min_idx[i] = j
    return min_idx

@numba.njit(parallel=True)
def squared_distance_sum(
    data: np.ndarray[tuple[int, int]],
    vec: np.ndarray[tuple[int, int]],
    idx: np.ndarray[tuple[int], np.dtype[np.int32]]
) -> float:
    n, d = data.shape
    loss = np.zeros((n), dtype=np.float64)

    for i in numba.prange(n):
        for k in range(d):
            loss[i] += float(data[i][k] - vec[idx[i]][k]) ** 2

    return np.sum(loss)