"""Chạy nhóm thực nghiệm A/B/C (+ B2: demo quá khớp). Dùng:
    python run_experiments.py --group A   (hoặc B, B2, C, all)
Kết quả từng lần chạy -> results/group_X.csv ; đường cong loss -> logs/ ; checkpoint -> checkpoints/
"""
import argparse, os, copy, json, pandas as pd, torch
import config
from data import load_datasets
from train import train_model, predict
from evaluate import regression_metrics


def run_one(group, tag, cfg, seed, sets, rows_path, save_ckpt=False):
    df_tr = sets["train_pool"].iloc[:cfg["n_train"]]          
    ck = f"checkpoints/{group}_{tag}_seed{seed}.pt" if save_ckpt else None
    model, hist, info = train_model(cfg, df_tr, sets["val"], seed, ckpt_path=ck)
    row = dict(group=group, tag=tag, seed=seed, n_train=cfg["n_train"], hidden=json.dumps(cfg["hidden"]),
               n_layers=len(cfg["hidden"]), width=cfg["hidden"][0],
               n_params=sum(p.numel() for p in model.parameters()), **info)
    for name, df in [("train", df_tr), ("val", sets["val"]), ("test", sets["test"]), ("testbig", sets["test_big"])]:
        for k, v in regression_metrics(df.y.values, predict(model, df)).items():
            row[f"{name}_{k}"] = v
    pd.DataFrame(hist, columns=["epoch", "train_loss", "val_loss"]).to_csv(f"logs/{group}_{tag}_seed{seed}.csv", index=False)
    pd.DataFrame([row]).to_csv(rows_path, mode="a", header=not os.path.exists(rows_path), index=False)
    return row


def grid(group):
    base = config.BASELINE
    out = []
    if group == "A":
        for A in config.A_VALUES:
            c = copy.deepcopy(base); c["n_train"] = A; out.append((f"A{A}", c))
    elif group == "B":
        for B in config.B_VALUES:
            c = copy.deepcopy(base); c["hidden"] = [B]; out.append((f"B{B}", c))
    elif group == "B2":   
        for B in [2, 4, 8, 16, 32, 64, 128]:
            c = copy.deepcopy(base); c["hidden"] = [B]; c["n_train"] = 40; c["max_epochs"] = 1500; c["patience"] = 1500
            out.append((f"B2_{B}", c))
    elif group == "C":
        for C in config.C_VALUES:
            c = copy.deepcopy(base); c["hidden"] = [config.C_WIDTH] * C; out.append((f"C{C}", c))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--group", default="all"); a = ap.parse_args()
    for d in ["logs", "results", "checkpoints", "data"]: os.makedirs(d, exist_ok=True)
    sets = load_datasets()
    groups = ["A", "B", "C", "B2"] if a.group == "all" else [a.group]
    for g in groups:
        path = f"results/group_{g}.csv"
        done = set()
        if os.path.exists(path):
            d = pd.read_csv(path); done = set(zip(d.tag, d.seed))
        for tag, cfg in grid(g):
            for s in config.SEEDS:
                if (tag, s) in done: continue
                r = run_one(g, tag, cfg, s, sets, path, save_ckpt=True)
                print(f"[{g}] {tag} seed={s} ep={r['best_epoch']}/{r['epochs_run']} val={r['val_mse']:.2e} "
                      f"test={r['test_mse']:.2e} t={r['train_time']:.1f}s", flush=True)
