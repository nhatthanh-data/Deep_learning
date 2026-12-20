"""Xuất hình + bảng từ results/*.csv, logs/*.csv và checkpoint. Chạy: python make_figures.py"""
import os, json, glob, numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
import config
from data import load_datasets, gaussian_2d, X1_RANGE, X2_RANGE, MU, COV
from model import MLP
from train import predict

os.makedirs("figures", exist_ok=True); os.makedirs("results", exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 130})
sets = load_datasets()
G1, G2 = np.meshgrid(np.linspace(*X1_RANGE, 80), np.linspace(*X2_RANGE, 120)); Z = gaussian_2d(G1, G2)

#Hình dữ liệu 
fig = plt.figure(figsize=(11, 4.6))
ax = fig.add_subplot(1, 2, 1, projection="3d")
ax.plot_surface(G1, G2, Z, cmap="viridis", alpha=.8, linewidth=0)
ax.set_title("Bề mặt hàm Gaussian thật f(x1,x2)"); ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("y")
ax = fig.add_subplot(1, 2, 2, projection="3d")
for k, c, m in [("train_pool", "tab:blue", "o"), ("val", "tab:orange", "^"), ("test", "tab:red", "s")]:
    d = sets[k]; ax.scatter(d.x1, d.x2, d.y, s=6 if k == "train_pool" else 14, c=c, marker=m, label=f"{k} (n={len(d)})", alpha=.6)
ax.set_title("Scatter 3D: train / val / test"); ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("y"); ax.legend(loc="upper left", fontsize=8)
plt.tight_layout(); plt.savefig("figures/fig_data_3d.png"); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
for a, col in zip(ax, ["x1", "x2", "y"]):
    for k, c in [("train_pool", "tab:blue"), ("val", "tab:orange"), ("test", "tab:red")]:
        a.hist(sets[k][col], bins=30, density=True, alpha=.45, color=c, label=k)
    a.set_title(f"Phân bố {col}"); a.set_xlabel(col); a.set_ylabel("mật độ")
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig("figures/fig_data_hist.png"); plt.close()
stats = pd.concat({k: sets[k][["x1", "x2", "y"]].describe().T[["mean", "std", "min", "max"]] for k in ["train_pool", "val", "test"]})
stats.round(4).to_csv("results/data_stats.csv")

#Tổng hợp theo cấu hình
def agg(df, key):
    cols = ["train_mse", "val_mse", "test_mse", "test_mae", "test_rmse", "test_r2", "testbig_mse", "train_time", "best_epoch", "n_params"]
    g = df.groupby(key)[cols].agg(["mean", "std"]); g.columns = [f"{a}_{b}" for a, b in g.columns]; return g.reset_index()

R = {g: pd.read_csv(f"results/group_{g}.csv") for g in ["A", "B", "B2", "C"] if os.path.exists(f"results/group_{g}.csv")}
S = {}
if "A" in R: S["A"] = agg(R["A"], "n_train")
if "B" in R: S["B"] = agg(R["B"], "width")
if "B2" in R: S["B2"] = agg(R["B2"], "width")
if "C" in R: S["C"] = agg(R["C"], "n_layers")
for g, d in S.items(): d.to_csv(f"results/summary_{g}.csv", index=False)

def band(ax, x, d, col, label, c, logy=True, **kw):
    m, s = d[f"{col}_mean"].values, d[f"{col}_std"].values
    ax.plot(x, m, "o-", color=c, label=label, **kw); ax.fill_between(x, np.maximum(m - s, m * 0.3), m + s, color=c, alpha=.15)
    if logy: ax.set_yscale("log")

for g, xcol, xl in [("A", "n_train", "Số mẫu huấn luyện A"), ("B", "width", "Số nơ-ron tầng ẩn B"), ("C", "n_layers", "Số tầng ẩn C")]:
    if g not in S: continue
    d = S[g]; x = d[xcol].values
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    band(ax[0], x, d, "train_mse", "train", "tab:blue"); band(ax[0], x, d, "val_mse", "validation", "tab:orange"); band(ax[0], x, d, "test_mse", "test", "tab:red")
    ax[0].set_xlabel(xl); ax[0].set_ylabel("MSE (thang log)"); ax[0].set_title(f"Nhóm {g}: MSE theo {xl.lower()}"); ax[0].legend()
    band(ax[1], x, d, "test_mae", "MAE", "tab:green"); band(ax[1], x, d, "test_rmse", "RMSE", "tab:purple")
    ax[1].set_xlabel(xl); ax[1].set_ylabel("sai số test (thang log)"); ax[1].set_title("MAE / RMSE trên test"); ax[1].legend()
    if g == "B": ax[0].set_xscale("log"); ax[1].set_xscale("log")
    plt.tight_layout(); plt.savefig(f"figures/fig_group_{g}.png"); plt.close()

if "C" in S:
    d = S["C"]; fig, ax = plt.subplots(1, 3, figsize=(12, 3.6)); x = d.n_layers.values
    band(ax[0], x, d, "test_mse", "test MSE", "tab:red"); ax[0].set_title("Test MSE"); ax[0].set_xlabel("Số tầng ẩn C")
    ax[1].bar(x, d.train_time_mean, yerr=d.train_time_std, color="tab:gray"); ax[1].set_title("Thời gian huấn luyện (s)"); ax[1].set_xlabel("Số tầng ẩn C")
    ax[2].bar(x, d.best_epoch_mean, yerr=d.best_epoch_std, color="tab:cyan"); ax[2].set_title("Epoch tốt nhất (hội tụ)"); ax[2].set_xlabel("Số tầng ẩn C")
    plt.tight_layout(); plt.savefig("figures/fig_group_C_time.png"); plt.close()
    fig, ax = plt.subplots(figsize=(6, 4))
    for C in config.C_VALUES:
        L = pd.read_csv(f"logs/C_C{C}_seed0.csv"); ax.plot(L.epoch, L.val_loss, label=f"C={C}")
    ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("validation MSE (đã chuẩn hoá)"); ax.set_title("Hội tụ validation loss theo độ sâu (seed 0)"); ax.legend()
    plt.tight_layout(); plt.savefig("figures/fig_group_C_loss.png"); plt.close()

if "B2" in S:
    d = S["B2"]; x = d.width.values; fig, ax = plt.subplots(figsize=(6, 4))
    band(ax, x, d, "train_mse", "train", "tab:blue"); band(ax, x, d, "val_mse", "validation", "tab:orange"); band(ax, x, d, "test_mse", "test", "tab:red")
    ax.set_xscale("log"); ax.set_xlabel("Số nơ-ron B (A = 40)"); ax.set_ylabel("MSE"); ax.set_title("B2: ít dữ liệu (A=40) – khoảng cách train/test"); ax.legend()
    plt.tight_layout(); plt.savefig("figures/fig_group_B2.png"); plt.close()

#Đường cong học của baseline
fig, ax = plt.subplots(figsize=(6, 4))
for s in config.SEEDS:
    p = f"logs/A_A1000_seed{s}.csv"
    if os.path.exists(p):
        L = pd.read_csv(p); ax.plot(L.epoch, L.train_loss, "-", color="tab:blue", alpha=.6, label="train" if s == 0 else None)
        ax.plot(L.epoch, L.val_loss, "--", color="tab:orange", alpha=.8, label="validation" if s == 0 else None)
ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("MSE (đã chuẩn hoá)"); ax.set_title("Loss theo epoch – baseline (A=1000)"); ax.legend()
plt.tight_layout(); plt.savefig("figures/fig_baseline_loss.png"); plt.close()

#Chọn mô hình cuối: cấu hình có val MSE trung bình thấp nhất (không dùng test)
allr = pd.concat([R[g] for g in ["A", "B", "C"] if g in R])
allr = allr[allr.n_train == 1000]                      # so sánh công bằng cùng A=1000
cand = allr.groupby(["hidden"]).val_mse.mean().sort_values()
best_hidden = cand.index[0]
sub = allr[allr.hidden == best_hidden].sort_values("val_mse").iloc[0]
ckpt = f"checkpoints/{sub.group}_{sub.tag}_seed{sub.seed}.pt"
cp = torch.load(ckpt); cfg = cp["cfg"]
model = MLP(cfg["hidden"], activation=cfg["activation"]); model.load_state_dict(cp["state_dict"]); model.eval()
os.makedirs("checkpoints", exist_ok=True); torch.save(cp, "checkpoints/best_model.pt")
json.dump(dict(selected_by="validation MSE (mean over seeds, A=1000)", hidden=json.loads(best_hidden), ckpt=ckpt,
               val_mse_mean=float(cand.iloc[0])), open("results/selected_model.json", "w"), indent=1)

t = sets["test"]; yh = predict(model, t)
from evaluate import regression_metrics
m = regression_metrics(t.y, yh); json.dump(m, open("results/final_test_metrics.json", "w"), indent=1)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(t.y, yh, s=18, c="tab:red"); lim = [0, t.y.max() * 1.05]; ax[0].plot(lim, lim, "k--", lw=1)
ax[0].set_xlabel("y thật"); ax[0].set_ylabel("ŷ dự đoán"); ax[0].set_title(f"Test: y vs ŷ (MSE={m['mse']:.2e}, R²={m['r2']:.4f})")
res = yh - t.y.values; ax[1].scatter(t.y, res, s=18, c="tab:purple"); ax[1].axhline(0, c="k", lw=1)
ax[1].set_xlabel("y thật"); ax[1].set_ylabel("sai số ŷ − y"); ax[1].set_title("Phần dư trên test"); plt.tight_layout(); plt.savefig("figures/fig_final_yyhat.png"); plt.close()

grid = pd.DataFrame({"x1": G1.ravel(), "x2": G2.ravel()}); Zh = predict(model, grid).reshape(G1.shape)
fig = plt.figure(figsize=(13, 4.2))
ax = fig.add_subplot(1, 3, 1, projection="3d"); ax.plot_surface(G1, G2, Z, cmap="viridis", linewidth=0); ax.set_title("Bề mặt thật")
ax = fig.add_subplot(1, 3, 2, projection="3d"); ax.plot_surface(G1, G2, Zh, cmap="plasma", linewidth=0); ax.scatter(t.x1, t.x2, t.y, c="k", s=6); ax.set_title("Bề mặt MLP xấp xỉ (chấm: test)")
ax = fig.add_subplot(1, 3, 3); im = ax.contourf(G1, G2, np.abs(Zh - Z), 30, cmap="magma"); plt.colorbar(im, ax=ax); ax.set_title("|ŷ − y| trên lưới"); ax.set_xlabel("x1"); ax.set_ylabel("x2")
plt.tight_layout(); plt.savefig("figures/fig_final_surface.png"); plt.close()

#B nhỏ: minh hoạ thiếu khớp B=1,2,3,10 cạnh nhau
fig, axs = plt.subplots(1, 4, figsize=(14, 3.4))
for a, B in zip(axs, [1, 2, 4, 10]):
    c = torch.load(f"checkpoints/B_B{B}_seed0.pt"); mm = MLP(c["cfg"]["hidden"]); mm.load_state_dict(c["state_dict"])
    Zb = predict(mm, grid).reshape(G1.shape); im = a.contourf(G1, G2, Zb, 20, cmap="viridis", vmin=0, vmax=Z.max()); a.set_title(f"B = {B}"); a.set_xlabel("x1"); a.set_ylabel("x2")
plt.suptitle("Bề mặt xấp xỉ (đường đồng mức) theo độ rộng B"); plt.tight_layout(); plt.savefig("figures/fig_B_surfaces.png"); plt.close()
print("OK", m, best_hidden)
