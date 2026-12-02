import numpy as np
import argparse, json, time
from pathlib import Path
from ncb.nb1 import NB1
from ncb.nb2 import NB2, ADAM_LR_GRID, LR_GRID
from ncb.nb3 import NB3
from ncb.baselines import LinUCB, CTS, Banditron

K = 7
D = 94
GAMMA = 0.005
EXP3_GAMMA = 0.1
DRIFT_EVERY = 500_000
H_GRID = [1, 5, 25, 50, 100]
LR_GRID = [0.01, 0.1, 1.0]
LAST_N = 100_000  

def stream(y, T, K=7, drift = 500000, seed=67):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    for t in range(T):
        i = order[t % len(y)]
        yield t, i, (y[i] + (t // drift)) % K

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["nb1", "nb2", "nb3", "linucb", "cts", "banditron"], required=True)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--v", type=float, default=0.1)
    p.add_argument("--bgamma", type=float, default=0.01)
    p.add_argument("--T", type=int, required=True)
    p.add_argument("--H", type=int, choices=H_GRID)
    p.add_argument("--lr", type=float)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--opt", choices=["sgd", "adam"], default="sgd")
    p.add_argument("--loss", choices=["mse", "ce"], default="mse")
    p.add_argument("--act", choices=["sigmoid", "leaky"], default="sigmoid")
    p.add_argument("--seed", type=int, default=67)
    p.add_argument("--nb3_feedback", choices=["played", "all"], default="played")
    p.add_argument("--no_iw", action="store_true")
    p.add_argument("--out", default="results/raw")
    args = p.parse_args()

    d = np.load("data/covtype_binned.npz")
    idx, y = d["idx"], d["y"]
    iw = not args.no_iw
    extra = {"exp3_feedback": args.nb3_feedback} if args.algo == "nb3" else {}

    if args.algo == "nb1":
        algo = NB1(K=K, H=args.H, D=D, lr=args.lr, gamma=GAMMA, seed=args.seed, iw=iw, opt=args.opt, loss=args.loss, act=args.act)
        tag = f"nb1_H{args.H}_lr{args.lr}_{args.opt}_{args.loss}_{args.act}"
    elif args.algo in ("nb2", "nb3"):
        grid = ADAM_LR_GRID if args.opt == "adam" else LR_GRID
        NB2orNB3 = NB2 if args.algo == "nb2" else NB3
        algo = NB2orNB3(K=K, D=D, gamma=GAMMA, exp3_gamma=EXP3_GAMMA, beta=args.beta, seed=args.seed, iw=iw, lr_grid=grid, opt=args.opt, loss=args.loss, act=args.act, **extra)
        tag = f"{NB2orNB3.__name__}_beta{args.beta}_{args.opt}_{args.loss}_{args.act}"
        if args.algo == "nb3":
            tag += f"fb{args.nb3_feedback}"
    elif args.algo == "linucb":
        algo = LinUCB(K=K, D=D, alpha=args.alpha, seed=args.seed)
        tag = f"linucb_alpha{args.alpha}"
    elif args.algo == "cts":
        algo = CTS(K=K, D=D, v=args.v, seed=args.seed)
        tag = f"cts_v{args.v}"
    elif args.algo == "banditron":
        algo = Banditron(K=K, D=D, gamma=args.bgamma, seed=args.seed)
        tag = f"banditron_gamma{args.bgamma}"
    
    rewards = np.zeros(args.T, dtype=np.uint8)
    
    t0 = time.time()
    for t, i, label in stream(y, args.T, K=K, drift=DRIFT_EVERY, seed=args.seed):
        arm = algo.select(idx[i])
        r = int(arm == label)
        algo.update(arm, r)
        rewards[t] = r
        if (t + 1) % 50_000 == 0:
            print(f"t={t+1:>9,}  acc(last 50k)={rewards[t-49_999:t+1].mean():.3f}  "
                  f"{(t+1)/(time.time()-t0):,.0f} steps/s", flush=True)

    n = min(LAST_N, args.T)
    print(f"classification rate on last {n:,} predictions: {rewards[-n:].mean():.3f}")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    path = Path(args.out) / f"{tag}_T{args.T}_seed{args.seed}_iw{iw}.npz"
    np.savez_compressed(path, rewards=rewards, config=json.dumps(vars(args)))
    print("saved", path)


if __name__ == "__main__":
    main()