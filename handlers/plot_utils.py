import matplotlib.pyplot as plt
import config


def save(name, show=False):
    config.PLOTS.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(config.PLOTS / f"{name}.png", dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    plt.close("all")
