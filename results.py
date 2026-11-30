from torchvision.datasets import FashionMNIST
import matplotlib.pyplot as plt
import torch
from pathlib import Path
import math
import argparse


def load_model_dict(model_name: str):
    try:
        return torch.load(model_name)
    except FileNotFoundError:
        print("No model of name '" + model_name + "' found")
    except:
        print("Error loading model '" + model_name + "', exiting...")
        exit(1)

def get_config(model_name: str) -> dict:
    parts = Path(model_name).stem.split("_")
    if parts[-1] == "checkpoint":
        parts.pop()
    return {
        "dataset_name": "_".join(parts[1:-4]),
        "nb_blocks": int(parts[-4]),
        "cond_channels": int(parts[-3]),
        "nb_channels": int(parts[-2]),
        "nb_epochs": int(parts[-1]),
    }

def plot_config_table(table_ax, configs, plot_ax=None):
    if isinstance(configs, dict):
        configs = [configs]
    table_ax.axis("off")
    cols = ["", "Dataset", "Blocks", "Cond", "Ch", "Epochs"]
    rows = [
        ["", c["dataset_name"], c["nb_blocks"], c["cond_channels"], c["nb_channels"], c["nb_epochs"]]
        for c in configs
    ]
    table = table_ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    if plot_ax is not None:
        for i, line in enumerate(plot_ax.get_lines(), start=1):
            table[(i, 0)].set_facecolor(line.get_color())
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    return table

def plot_loss(model_dict: dict, config: dict, ax=None):
    if ax is None:
        _, ax = plt.subplots()

    nb_epochs = config["nb_epochs"]
    losses = model_dict["losses"]
    epochs_loss = range(nb_epochs)

    ax.set_title("MSE Loss")
    ax.plot(epochs_loss, losses.cpu().numpy())
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")

    return ax


def plot_fid(model_dict: dict, config: dict, ax=None):
    if ax is None:
        fig, ax = plt.subplots()
    nb_epochs = config["nb_epochs"]
    losses = model_dict["losses"]
    fid_scores = model_dict["fid_scores"]
    fid_frequency = math.ceil(len(losses) / len(fid_scores))

    epochs_fid = range(0, nb_epochs, fid_frequency)

    ax.set_title("FID")
    ax.plot(epochs_fid, fid_scores.cpu().numpy())
    ax.set_xlabel("Epoch")
    ax.set_ylabel("FID")

    return ax


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--file", "-f", type = str, help="Model to plot informations")

    args = parser.parse_args()

    model_dict = load_model_dict(args.file)
    config = get_config(args.file)

    plt.figure()
    plt.suptitle(f"Diffusion model")
    ax1 = plt.subplot(1, 3, 1)
    plot_loss(model_dict, config, ax=ax1)
    ax2 = plt.subplot(1, 3, 2)
    plot_fid(model_dict, config, ax=ax2)
    ax3 = plt.subplot(1, 3, 3)
    plot_config_table(ax3, config, ax1)
    plt.show()