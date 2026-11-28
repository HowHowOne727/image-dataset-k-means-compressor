import numpy as np
import numba
from typing import Iterable

class KMeans:
    def __init__(
        self,
        catagories: int,
        d_vector: int
    ) -> None:
        self.catagories = catagories
        self.d_vector = d_vector
        self.vec: np.ndarray[tuple[int, int], np.dtype[np.float32]] = np.zeros((catagories, d_vector), dtype=np.float32)
        self._vec_squared = np.zeros((catagories), dtype=np.float64)    # cache for calculating distances
        self._inited_steps = 0

    def init_vec_step(self, data: np.ndarray[tuple[int, int]]) -> bool:
        if self._inited_steps >= self.catagories:
            return False
        if data.shape[1] != self.d_vector:
            raise ValueError("")

        k_meanspp_init_step(
            data=data,
            vec=self.vec,
            vec_squared=self._vec_squared,
            curr_step=self._inited_steps,
            rand_seed=np.random.randint(0, 2**31-1)
        )
        self._inited_steps += 1
        return True

    def mini_batch_train_step(self, data: np.ndarray[tuple[int, int]]):
        self.vec, self._vec_squared = k_means_step(data, self.vec, self._vec_squared)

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
        catagories: int,
        d_vector: int,
        n_init: int
    ) -> None:
        self.catagories = catagories
        self.d_vector = d_vector
        self.n_init = n_init
        self.k_means: list[KMeans] = []

    def get_curr_layers(self) -> int:
        return len(self.k_means)

    def fit_data(self, data: np.ndarray[tuple[int, int]]):
        curr_target = data
        result = np.zeros_like(data, dtype=np.float32)
        for i in range(len(self.k_means)):
            idx = self.k_means[i].predict(curr_target)
            curr_res = self.k_means[i].vec[idx]
            result += curr_res
            curr_target = data - result
        return result

    def get_curr_target(self, data: np.ndarray[tuple[int, int]]):
        return data - self.fit_data(data)

    def init_layer(self, datas: Iterable[np.ndarray[tuple[int, int]]]):
        """ init `n_init` of `KMeans`"""
        self.curr_k_meanses: list[KMeans] = []
        data_iter = iter(datas)
        for i in range(self.n_init):
            self.curr_k_meanses.append(KMeans(self.catagories, self.d_vector))
            for s in range(self.catagories):
                try:
                    data = next(data_iter)
                except StopIteration:   # reset iterator
                    data_iter = iter(datas)
                    data = next(data_iter)
                target = self.get_curr_target(data)
                self.curr_k_meanses[-1].mini_batch_train_step(target)
                print(f"\033[2K\rcandidate: {i+1}/{self.n_init}, {s+1}/{self.catagories}", end='')
        print("\ndone.")

    def train_layer(self, datas: Iterable[np.ndarray[tuple[int, int]]], steps: int):
        data_iter = iter(datas)
        for i in range(self.n_init):
            for s in range(steps):
                print(f"\033[2K\rnumber {i+1} candidate, steps: {s+1} / {steps}", end='')
                try:
                    data = next(data_iter)
                except StopIteration:
                    data_iter = iter(datas)
                    data = next(data_iter)
                target = self.get_curr_target(data)
                self.curr_k_meanses[i].mini_batch_train_step(target)
        print("\ndone.")

    def valid_layer(self, datas: Iterable[np.ndarray[tuple[int, int]]]):
        """ Note that the `datas` here cannot be infinitive iter. """
        losses = np.zeros((self.n_init), dtype=np.float64)
        num_datas = 0
        for data in datas:
            num_datas += 1
            print(f"\033[2K\rdatas: {num_datas}, losses: {losses}", end='\r')
            target = self.get_curr_target(data)
            for i in range(self.n_init):
                idx = self.curr_k_meanses[i].predict(target)
                # squared distance to target as the loss
                losses[i] += np.sum((target - self.curr_k_meanses[i].vec[idx]).astype(np.float64) ** 2)
        min_loss = np.inf
        min_idx = 0
        for i in range(self.n_init):
            if losses[i] < min_loss:
                min_loss = losses[i]
                min_idx = i
        self.k_means.append(self.curr_k_meanses[min_idx])
        self.curr_k_meanses.clear()
        print()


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
            res[i] += float(x[i][j]) ** 2
    return res

@numba.njit(parallel=True)
def k_meanspp_init_step(
    data: np.ndarray[tuple[int, int]],
    vec: np.ndarray[tuple[int, int]],
    vec_squared: np.ndarray[tuple[int], np.dtype[np.float64]],
    curr_step: int,
    rand_seed: int
) -> None:
    """k-means++ initialization step"""
    n, d = data.shape
    c, d = vec.shape
    np.random.seed(rand_seed)

    data_squared = square_sum(data)

    if curr_step == 0:
        vec[curr_step] = data[np.random.randint(0, n)]
        for i in range(c):
            vec_squared[curr_step] += float(vec[curr_step][i]) ** 2
        return  # pruning here if curr_step is 0

    # curr_steps > 0
    nearest_dis_squared = np.full((n), np.inf, dtype=np.float64)
    for i in numba.prange(n):
        for j in range(curr_step):
            dis = data_squared[i] + vec_squared[j]
            for k in range(d):
                dis -= 2.0 * data[i, k] * vec[j, k]
            dis = max(dis, 0.0)
            nearest_dis_squared[i] = min(nearest_dis_squared[i], dis)

    choosed_idx = weighted_sample(nearest_dis_squared / np.sum(nearest_dis_squared))
    vec[curr_step] = data[choosed_idx]
    for i in range(d):
        vec_squared[curr_step] += float(vec[curr_step][i]) ** 2

@numba.njit(parallel=True)
def k_means_step(
    data: np.ndarray[tuple[int, int]],
    vec: np.ndarray[tuple[int, int], np.dtype[np.float32]],
    vec_squared: np.ndarray[tuple[int], np.dtype[np.float64]]
) -> tuple[np.ndarray[tuple[int, int], np.dtype[np.float32]], np.ndarray[tuple[int], np.dtype[np.float64]]]:
    n = data.shape[0]
    d = data.shape[1]
    c = vec.shape[0]

    min_idx = k_means_predict(data, vec, vec_squared)

    new_vec_cnt = np.zeros((c), dtype=np.int32)
    new_vec = np.zeros((c, d), dtype=np.float64)
    for i in range(n):
        new_vec_cnt[min_idx[i]] += 1
        new_vec[min_idx[i]] += data[i]

    for i in numba.prange(c):
        if new_vec_cnt[i] != 0:
            new_vec[i] /= new_vec_cnt[i]
        else:
            new_vec[i] = vec[i]

    return new_vec.astype(np.float32), square_sum(new_vec)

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