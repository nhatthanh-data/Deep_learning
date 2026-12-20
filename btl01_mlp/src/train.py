"""Vòng lặp huấn luyện tự cài đặt: forward -> loss -> zero_grad -> backward -> step."""
import time, copy, random, numpy as np, torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from model import MLP
from data import Y_MAX, to_xy
from evaluate import regression_metrics

torch.set_num_threads(1)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def make_optimizer(name, params, lr):
    return {"adam": lambda: torch.optim.Adam(params, lr=lr),
            "sgd": lambda: torch.optim.SGD(params, lr=lr, momentum=0.9)}[name]()


def train_model(cfg, df_train, df_val, seed, device="cpu", ckpt_path=None):
    set_seed(seed)
    Xtr, ytr = map(torch.from_numpy, to_xy(df_train))
    Xva, yva = map(torch.from_numpy, to_xy(df_val))
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=cfg["batch_size"], shuffle=True, generator=g)
    model = MLP(cfg["hidden"], activation=cfg["activation"]).to(device)
    opt = make_optimizer(cfg["optimizer"], model.parameters(), cfg["lr"])
    crit = nn.MSELoss()
    Xva, yva = Xva.to(device), yva.to(device)

    hist, best, best_state, best_ep, bad = [], float("inf"), None, 0, 0
    t0 = time.perf_counter()
    for ep in range(1, cfg["max_epochs"] + 1):
        model.train()
        run, n = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)               
            loss = crit(pred, yb)          
            opt.zero_grad()                 
            loss.backward()                
            opt.step()                    
            run += loss.item() * len(xb); n += len(xb)
        model.eval()
        with torch.no_grad():
            val_loss = crit(model(Xva), yva).item()
        hist.append((ep, run / n, val_loss))
        if val_loss < best - 1e-9:
            best, best_ep, bad = val_loss, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)      
    if ckpt_path:
        torch.save({"state_dict": best_state, "cfg": cfg, "seed": seed, "best_epoch": best_ep}, ckpt_path)
    return model, hist, dict(best_epoch=best_ep, epochs_run=len(hist), train_time=train_time)


@torch.no_grad()
def predict(model, df, device="cpu"):
    """Trả về ŷ theo thang gốc của y."""
    model.eval()
    X, _ = to_xy(df)
    return model(torch.from_numpy(X).to(device)).cpu().numpy().ravel() * Y_MAX
