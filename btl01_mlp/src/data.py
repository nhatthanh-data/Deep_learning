"""Sinh, lưu và chuẩn hoá dữ liệu Gaussian 2 chiều."""
import numpy as np, pandas as pd, os
import config

MU  = np.array([0.0, 0.0])
COV = np.array([[0.3, -0.5], [-0.5, 2.0]])      
X1_RANGE, X2_RANGE = (-2.0, 2.0), (-4.0, 4.0)
_INV, _DET = np.linalg.inv(COV), np.linalg.det(COV)
Y_MAX = 1.0 / (2 * np.pi * np.sqrt(_DET))       

def gaussian_2d(x1, x2, mu=MU, cov=COV):
    """f(x) = 1/(2*pi*sqrt|C|) * exp(-0.5 (x-mu)^T C^-1 (x-mu))."""
    inv, det = np.linalg.inv(cov), np.linalg.det(cov)
    d1, d2 = np.asarray(x1) - mu[0], np.asarray(x2) - mu[1]
    q = inv[0, 0] * d1**2 + (inv[0, 1] + inv[1, 0]) * d1 * d2 + inv[1, 1] * d2**2
    return np.exp(-0.5 * q) / (2 * np.pi * np.sqrt(det))


def _sample(n, rng):
    x1 = rng.uniform(*X1_RANGE, n); x2 = rng.uniform(*X2_RANGE, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": gaussian_2d(x1, x2)})


def make_datasets(seed=config.DATA_SEED, save_dir="data"):
    """4 tập độc lập (mỗi tập một RNG con từ SeedSequence => không rò rỉ giữa các tập)."""
    ss = np.random.SeedSequence(seed).spawn(4)
    sets = {"train_pool": _sample(config.N_POOL, np.random.default_rng(ss[0])),
            "val":        _sample(config.N_VAL, np.random.default_rng(ss[1])),
            "test":       _sample(config.N_TEST, np.random.default_rng(ss[2])),
            "test_big":   _sample(config.N_TEST_BIG, np.random.default_rng(ss[3]))}
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        for k, v in sets.items():
            v.to_csv(f"{save_dir}/{k}.csv", index=False)
    return sets


def load_datasets(save_dir="data"):
    if not os.path.exists(f"{save_dir}/train_pool.csv"):
        return make_datasets(save_dir=save_dir)
    return {k: pd.read_csv(f"{save_dir}/{k}.csv") for k in ["train_pool", "val", "test", "test_big"]}


def to_xy(df):
    """Chuẩn hoá cố định theo miền (không phụ thuộc thống kê train): x1/2, x2/4, y/Y_MAX."""
    X = np.stack([df.x1.values / 2.0, df.x2.values / 4.0], 1).astype(np.float32)
    y = (df.y.values / Y_MAX).astype(np.float32)[:, None] if "y" in df else None
    return X, y


if __name__ == "__main__":
    s = make_datasets()
    print({k: len(v) for k, v in s.items()}, "-> đã lưu vào data/")
