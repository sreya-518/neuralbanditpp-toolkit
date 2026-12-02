import matplotlib.pyplot as plt
import numpy as np

data = np.load("curves_100k.npz")
styles = {"Random": "k:"}

for name in data.files:
    runs = data[name] 
    mean = runs.mean(axis=0)
    rounds = np.arange(1, len(mean) + 1)
    plt.plot(rounds, mean, styles.get(name, "-"), label=name)
    print(f"{name}: final regret {mean[-1]:.0f}, accuracy {1 - mean[-1] / len(mean):.3f}")

plt.xlabel("Time steps")
plt.ylabel("Cumulative regret")
plt.grid(axis="y", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig("cumulative_regret.png", dpi=150)
plt.show()