from torchvision.datasets import FashionMNIST
import matplotlib.pyplot as plt
import torch
from pathlib import Path
import math
import argparse
import os
from diffusion import diffusion_step, diffusion_step_single, build_sigma_schedule


def load_config(model_name: str):
    try:
        return torch.load(model_name, weights_only=False)
    except FileNotFoundError:
        print("No model of name '" + model_name + "' found")
    except:
        print("Error loading model '" + model_name + "', exiting...")
        exit(1)

def plot_config_table(table_ax, configs, plot_ax=None):
    if isinstance(configs, dict):
        configs = [configs]
    table_ax.axis("off")
    cols = ["Color", "Model Name", "Dataset", "Blocks", "Cond", "Ch", "Kernel size", "Epochs", "Training time", "use_grad_norm_clip"]
    rows = [
        ["", f"Model {i}", c["dataset_name"], c["nb_blocks"], c["cond_channels"], c["nb_channels"], c["kernel_size"], len(c["losses"]), f"{c['training_time']:.2f}", f"{c['grad_norm_clip'] if 'grad_norm_clip' in c else 'N/A'}"]
        for i, c in enumerate(configs, start=1)
    ]
    table = table_ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.auto_set_column_width(list(range(len(cols))))
    if plot_ax is not None:
        for i, line in enumerate(plot_ax.get_lines(), start=1):
            table[(i, 0)].set_facecolor(line.get_color())

    return table

def plot_loss(config: dict, ax=None):
    if ax is None:
        _, ax = plt.subplots()

    losses = config["losses"]
    epochs_loss = [i for i in range(len(losses))]

    ax.set_title("MSE Loss")
    ax.plot(epochs_loss, losses)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")

    return ax



def plot_fid(config: dict, ax=None):
    if ax is None:
        fig, ax = plt.subplots()
    losses = config["losses"]
    fid_scores = config["fid_scores"]
    fid_frequency = config["fid_frequency"]

    epochs_fid = list(range(0, len(losses), fid_frequency))

    ax.set_title("FID")
    ax.plot(epochs_fid, fid_scores)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("FID")

    return ax

def plot_diffusion(configs, steps: int, save_dir: str = None, rho=7, sigma_min=2e-3, sigma_max=80):
    # Plot output of diffusion models from list of configs to compare them
    gpu = torch.cuda.is_available()
    device = torch.device('cuda:0' if gpu else 'cpu')

    if isinstance(configs, dict):
        configs = [configs]

    plt.figure(figsize=(30, 10))
    for i, config in enumerate(configs):
        sigmas = build_sigma_schedule(steps, rho, sigma_min, sigma_max).to(device)
        x = torch.randn(1, config["img_channels"], config["img_size"], config["img_size"], device=device) * sigmas[0]
        diffusion = diffusion_step(config["model"].eval(), x, sigmas, config["sigma_data"])

        plt.subplot(1, len(configs), i + 1)
        img = diffusion.detach().clamp(-1, 1).add(1).div(2).mul(255).byte().squeeze(0)
        if img.shape[0] == 1:
            img = img.squeeze(0)
        else:
            img = img.permute(1, 2, 0)
        plt.imshow(img.cpu().numpy(), cmap="gray" if img.ndim == 2 else None)
        plt.title(f"Model {i + 1}\nDataset: {config['dataset_name']}\nBlocks: {config['nb_blocks']}, Cond: {config['cond_channels']}, Ch: {config['nb_channels']}, Kernel size: {config['kernel_size']}\nEpochs: {len(config['losses'])}, Training time: {config['training_time']:.2f}s\nuse_grad_norm_clip: {config['grad_norm_clip'] if 'grad_norm_clip' in config else 'N/A'}\nFID: {f"{config['fid_scores'][-1]:.2f}" if len(config['fid_scores']) > 0 else 'N/A'}")
        plt.axis("off")
    plt.suptitle(f"Comparison of output of diffusion models")
    plt.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, f"diffusion_comparison.png"))
    plt.show()

def plot_model_diffusion(config: dict, steps: int, save_dir: str = None, rho=7, sigma_min=2e-3, sigma_max=80):
    # Plot output of diffusion step one by one for a given model configuration
    gpu = torch.cuda.is_available()
    device = torch.device('cuda:0' if gpu else 'cpu')
    sigmas = build_sigma_schedule(steps, rho, sigma_min, sigma_max).to(device)
    x = torch.randn(1, config["img_channels"], config["img_size"], config["img_size"], device=device) * sigmas[0]
    idx = 1

    plt.figure(figsize=(30, 10))
    for i, sigma in enumerate(sigmas):
        with torch.no_grad():
            x_pred, cout, cskip = diffusion_step_single(config["model"].eval() , x, sigma, config["sigma_data"])
            x_denoised = cskip * x + cout * x_pred
        d = (x - x_denoised) / sigma
        x = x + d * (sigmas[i + 1] - sigma) if i < len(sigmas) - 1 else x - d * sigma
        plt.subplot(1, len(sigmas), idx)
        img = x.detach().clamp(-1, 1).add(1).div(2).mul(255).byte().squeeze(0)
        if img.shape[0] == 1:
            img = img.squeeze(0)
        else:
            img = img.permute(1, 2, 0)
        plt.imshow(img.cpu().numpy(), cmap="gray" if img.ndim == 2 else None)
        plt.title(f"Step {i + 1}\nSigma: {sigma:.4f}")
        plt.axis("off")
        idx += 1
    plt.suptitle(f"Diffusion steps for model trained on {config['dataset_name']}\nwith {len(config['losses'])} epochs, {config['nb_blocks']} blocks, {config['cond_channels']} cond channels, and {config['nb_channels']} channels")
    plt.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, f"diffusion_steps_{config['dataset_name']}_{config['nb_blocks']}_{config['cond_channels']}_{config['nb_channels']}.png"))
    plt.show()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--file", "-f", type = str, help="Model to plot informations")
    parser.add_argument("--is_checkpoint", "-c", default = False, action="store_true", help="If the model is a checkpoint or not")
    parser.add_argument("--directory", "-d", type = str, help="Location where models are saved")
    parser.add_argument("--save_dir", "-s", type = str, help="Save the plots in this directory")

    args = parser.parse_args()

    if args.is_checkpoint:
        nb_subplots = 2
    else:
        nb_subplots = 3

    if args.file is None and args.directory is None:
        print("You must give either a file path or a directory path !")
        exit(1)

    if args.file:
        config = load_config(args.file)

        plt.figure()
        plt.suptitle(f"Diffusion model")
        ax1 = plt.subplot(1, nb_subplots, 1)
        plot_loss(config, ax=ax1)
        ax2 = plt.subplot(1, nb_subplots, 2)
        plot_fid(config, ax=ax2)
        if not args.is_checkpoint:
            ax3 = plt.subplot(1, nb_subplots, 3)
            plot_config_table(ax3, config, ax1)
        if args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
            plt.savefig(os.path.join(args.save_dir, "model_results.png"))
        plt.show()
    
    if args.directory:
        model_names = [
            os.path.join(args.directory, f)
            for f in os.listdir(args.directory)
            if os.path.isfile(os.path.join(args.directory, f))
        ]
        configs = [load_config(name) for name in model_names]

        plt.figure(figsize=(30, 10))
        plt.suptitle("Diffusion model")
        ax1 = plt.subplot(1, nb_subplots, 1)
        ax1.set_yscale("log")
        ax2 = plt.subplot(1, nb_subplots, 2)
        ax2.set_yscale("log")
            
        for i in range(len(model_names)):
            plot_loss(configs[i], ax=ax1)
            plot_fid(configs[i], ax=ax2)
        if not args.is_checkpoint:
            ax3 = plt.subplot(1, nb_subplots, 3)
            plot_config_table(ax3, configs, ax1)
        if args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
            plt.savefig(os.path.join(args.save_dir, "models_results.png"))
        plt.tight_layout()
        plt.show()

        plot_diffusion(configs, steps=50, save_dir=args.save_dir)

        #for i, config in enumerate(configs):
        #    plot_model_diffusion(config, save_dir=args.save_dir, steps=10, sigma_max=10)



