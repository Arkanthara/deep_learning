import matplotlib.pyplot as plt
import torch
import argparse
import os
from diffusion import diffusion_step, build_sigma_schedule


def load_config(model_name: str):
    gpu = torch.cuda.is_available()
    device = torch.device('cuda:0' if gpu else 'cpu')
    try:
        return torch.load(model_name, weights_only=False, map_location=device)
    except FileNotFoundError:
        print("No model of name '" + model_name + "' found")
        exit(1)

def plot_loss(config: dict, ax, idx: int = 1):

    losses = config["losses"]
    epochs_loss = [i for i in range(len(losses))]

    ax.set_title("MSE Loss")
    ax.plot(epochs_loss, losses, label=f"Model {idx}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.set_yscale("log")
    ax.legend()

    return ax

def plot_fid(config: dict, ax, idx: int = 1):

    losses = config["losses"]
    fid_scores = config["fid_scores"]
    fid_frequency = config["fid_frequency"]

    epochs_fid = list(range(0, len(losses), fid_frequency))

    ax.set_title("FID")
    ax.plot(epochs_fid, fid_scores, label=f"Model {idx}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("FID")
    ax.set_yscale("log")

    return ax

def plot_training_time_histogram_comparison(configs_CNN, configs_UNet, ax):
    # Plot histogram of training time side by side for CNN and UNet models on same figure
    training_times_CNN = [c["training_time"] for c in configs_CNN]
    training_times_UNet = [c["training_time"] for c in configs_UNet]

    bars_CNN = ax.bar(range(len(training_times_CNN)), training_times_CNN, width=0.4, label="CNN", align="center")
    bars_UNet = ax.bar([x + 0.4 for x in range(len(training_times_UNet))], training_times_UNet, width=0.4, label="UNet", align="center")
    ax.bar([0], [0], color="red", label="FID > 100")
    for bars, configs in [(bars_CNN, configs_CNN), (bars_UNet, configs_UNet)]:
        for bar, c in zip(bars, configs):
            if c["fid_scores"][-1] > 100:
                bar.set_edgecolor("red")
                bar.set_linewidth(4)
    ax.set_xticks([x + 0.2 for x in range(max(len(training_times_CNN), len(training_times_UNet)))], [f"Model {i + 1}" for i in range(max(len(training_times_CNN), len(training_times_UNet)))])
    ax.set_xlabel("Model")
    ax.set_ylabel("Training time (s)")
    ax.set_title("Training time of CNN and UNet models")
    ax.legend()
    return ax

def plot_training_time_histogram(configs, ax):
    training_times = [c["training_time"] for c in configs]

    hist = ax.bar(range(len(training_times)), training_times, width=0.4, label="Training time", align="center")
    ax.bar([0], [0], color="red", label="FID > 100")
    for bar, c in zip(hist, configs):
        if c["fid_scores"][-1] > 100:
            bar.set_edgecolor("red")
            bar.set_linewidth(4)
    ax.set_xticks(range(len(training_times)), [f"Model {i + 1}" for i in range(len(training_times))])
    ax.set_xlabel("Model")
    ax.set_ylabel("Training time (s)")
    ax.set_title("Training time of models")
    ax.legend()
    return ax

def plot_model_table(configs, ax, modulo: bool = False):
    if isinstance(configs, dict):
        configs = [configs]
    cols = ["Model Name", "Architecture", "Noise Ch", "Cond Ch", "Kernel size", "Epochs", "Training time", "Final FID", "use_grad_norm_clip"]
    rows = [
        [f"Model {int(i % (len(configs) / 2) + 1) if modulo else i + 1}", c["model_type"], c["noise_channels"], c["cond_channels"], c["kernel_size"], len(c["losses"]), f"{c['training_time']:.2f}", f"{c['fid_scores'][-1]:.2f}", c['grad_norm_clip']]
        for i, c in enumerate(configs)
    ]
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.auto_set_column_width(list(range(len(cols))))
    table.scale(1.3, 1.8)
    fid_values = [c["fid_scores"][-1] for c in configs]

    for i, fid in enumerate(fid_values):
        color = plt.cm.RdYlGn_r((fid - 10) / (40 - 10))
        table[(i + 1, cols.index("Final FID"))].set_facecolor(color)
    return table

def plot_diffusion(config, ax, steps: int, idx: int = 1, y=None, rho=7, sigma_min=2e-3, sigma_max=80):
    # Plot output of diffusion models from list of configs to compare them
    gpu = torch.cuda.is_available()
    device = torch.device('cuda:0' if gpu else 'cpu')

    sigmas = build_sigma_schedule(steps, rho, sigma_min, sigma_max).to(device)
    x = torch.randn(1, config["img_channels"], config["img_size"], config["img_size"], device=device) * sigmas[0]
    diffusion = diffusion_step(config["model"].eval(), x, sigmas, config["sigma_data"], y=y)

    img = diffusion.detach().clamp(-1, 1).add(1).div(2).mul(255).byte().squeeze(0)
    if img.shape[0] == 1:
        img = img.squeeze(0)
    else:
        img = img.permute(1, 2, 0)
    ax.imshow(img.cpu().numpy(), cmap="gray" if img.ndim == 2 else None)
    if y is not None:
        ax.set_title(f"Class {int(y.item())}")
    else:
        ax.set_title(f"Model {idx}")
    ax.axis("off")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--file", "-f", type = str, help="File path of the model to plot informations (don't support conditional models)")
    parser.add_argument("--directory", "-d", type = str, help="Directory where to find the models to plot informations")
    parser.add_argument("--compare", "-cmp", default = False, action="store_true", help="Compare CNN and UNet models in the directory. Default: False")
    parser.add_argument("--conditional", "-cond", default = False, action="store_true", help="Plot the results of the conditional model. Default: False")
    parser.add_argument("--save_dir", "-s", type = str, help="Directory where to save the plots. If not given, the plots will be displayed but not saved.")

    args = parser.parse_args()

    gpu = torch.cuda.is_available()
    device = torch.device('cuda:0' if gpu else 'cpu')

    if args.file is None and args.directory is None:
        print("You must give either a file path or a directory path !")
        exit(1)

    if args.file:
        config = load_config(args.file)

        plt.figure(figsize=(30, 6))
        plt.suptitle(f"Diffusion model")
        axes = [plt.subplot(1, 4, i + 1) for i in range(4)]
        plot_loss(config, ax=axes[0])
        plot_fid(config, ax=axes[1])
        plot_diffusion(config, ax=axes[2], steps=50)
        plot_model_table(config, ax=axes[3])
        plt.tight_layout()
        if args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
            plt.savefig(os.path.join(args.save_dir, "diffusion_single_model.png"))
        plt.show()
    
    if args.directory:
        model_names = [
            os.path.join(args.directory, f)
            for f in os.listdir(args.directory)
            if os.path.isfile(os.path.join(args.directory, f))
        ]
        configs = [load_config(name) for name in model_names]
        configs_CNN = [c for c in configs if c["model_type"] == "CNN"]
        configs_UNet = [c for c in configs if c["model_type"] == "UNet"]

        if args.compare:
            # Training time histogram
            plt.figure(figsize=(30, 10))
            ax1 = plt.subplot(1, 2, 1)
            ax2 = plt.subplot(1, 2, 2)
            plot_training_time_histogram_comparison(configs_CNN, configs_UNet, ax1)
            plot_model_table(configs, ax2, modulo=True)
            ax2.set_title("Model configurations\nCNN: 15 blocks, UNet: bottleneck 4")
            plt.tight_layout()
            if args.save_dir:
                os.makedirs(args.save_dir, exist_ok=True)
                plt.savefig(os.path.join(args.save_dir, "training_time_histogram_comparison.png"))
            plt.show()

            # Plot loss and FID for CNN and UNet models
            plt.figure(figsize=(30, 20))
            axes = [plt.subplot(2, 3, i + 1) for i in range(6)]

            # Plot loss and FID for CNN models
            for i, config in enumerate(configs_CNN):
                plot_loss(config, ax=axes[0], idx=i+1)
                plot_fid(config, ax=axes[1], idx=i+1)
            axes[0].set_title("MSE Loss for CNN models")
            axes[1].set_title("FID for CNN models")
            plot_model_table(configs_CNN, axes[2])
            axes[2].set_title("Model configurations for CNN models with 15 blocks")

            # Plot loss and FID for UNet models
            for i, config in enumerate(configs_UNet):
                plot_loss(config, ax=axes[3], idx=i+1)
                plot_fid(config, ax=axes[4], idx=i+1)
            axes[3].set_title("MSE Loss for UNet models")
            axes[4].set_title("FID for UNet models")
            plot_model_table(configs_UNet, axes[5])
            axes[5].set_title("Model configurations for UNet models with bottleneck 4")
            plt.tight_layout()
            plt.subplots_adjust(
                hspace=0.2,
                wspace=0.1,
                bottom=0.05
            )
            
            if args.save_dir:
                os.makedirs(args.save_dir, exist_ok=True)
                plt.savefig(os.path.join(args.save_dir, "models_results_comparison.png"))
            plt.show()

            # Plot diffusion results for CNN and UNet models
            assert len(configs_CNN) == len(configs_UNet), "Number of CNN and UNet models must be the same for comparison"
            assert len(configs_CNN) > 0, "No CNN models found for comparison"
            model_columns = len(configs_CNN)
            table_columns = 4
            fig = plt.figure(figsize=(5 * (model_columns + table_columns), 12))
            grid = fig.add_gridspec(2, model_columns + table_columns)

            for i, config in enumerate(configs_CNN):
                plot_diffusion(config, ax=fig.add_subplot(grid[0, i]), steps=50, idx=i+1)
            for i, config in enumerate(configs_UNet):
                plot_diffusion(config, ax=fig.add_subplot(grid[1, i]), steps=50, idx=i+1)

            ax_cnn_table = fig.add_subplot(grid[0, model_columns:])
            plot_model_table(configs_CNN, ax_cnn_table)
            ax_cnn_table.set_title("CNN models with 15 blocks")

            ax_unet_table = fig.add_subplot(grid[1, model_columns:])
            plot_model_table(configs_UNet, ax_unet_table)
            ax_unet_table.set_title("UNet models with bottleneck 4")

            fig.subplots_adjust(hspace=0.15, wspace=0.15)
            if args.save_dir:
                os.makedirs(args.save_dir, exist_ok=True)
                fig.savefig(os.path.join(args.save_dir, "diffusion_comparison.png"), bbox_inches="tight")
            plt.show()

        else:

            plt.figure(figsize=(30, 10))
            plt.suptitle("Diffusion model")
            ax1 = plt.subplot(1, 3, 1)
            ax1.set_yscale("log")
            ax2 = plt.subplot(1, 3, 2)
            ax2.set_yscale("log")
                
            for i in range(len(model_names)):
                plot_loss(configs[i], ax=ax1, idx=i+1)
                plot_fid(configs[i], ax=ax2, idx=i+1)
            plot_model_table(configs, plt.subplot(1, 3, 3))
            if args.save_dir:
                os.makedirs(args.save_dir, exist_ok=True)
                plt.savefig(os.path.join(args.save_dir, "models_results.png"))
            plt.tight_layout()
            plt.show()

            if len(configs) > 1:
                # Training time histogram
                plt.figure(figsize=(30, 10))
                ax1 = plt.subplot(1, 2, 1)
                ax2 = plt.subplot(1, 2, 2)
                plot_training_time_histogram(configs, ax1)
                plot_model_table(configs, ax2)
                ax2.set_title("Model configurations\nCNN: 15 blocks, UNet: bottleneck 4")
                plt.tight_layout()
                if args.save_dir:
                    os.makedirs(args.save_dir, exist_ok=True)
                    plt.savefig(os.path.join(args.save_dir, "training_time_histogram.png"))
                plt.show()

                # Plot diffusion results for all models
                assert len(configs) % 2 == 0, "Number of models must be even"
                model_columns = len(configs) // 2
                table_columns = 4
                fig = plt.figure(figsize=(5 * (model_columns + table_columns), 12))
                grid = fig.add_gridspec(2, model_columns + table_columns)

                for i, config in enumerate(configs):
                    if i < len(configs) // 2:
                        plot_diffusion(config, ax=fig.add_subplot(grid[0, i]), steps=50, idx=i+1)
                    else:
                        plot_diffusion(config, ax=fig.add_subplot(grid[1, i % model_columns]), steps=50, idx=i+1)

                ax1 = fig.add_subplot(grid[0, model_columns:])
                plot_model_table(configs[:len(configs) // 2], ax1)
                ax1.set_title("List of models")

                ax2 = fig.add_subplot(grid[1, model_columns:])
                plot_model_table(configs[len(configs) // 2:], ax2)
                ax2.set_title("List of models")

                fig.subplots_adjust(hspace=0.15, wspace=0.15)
                if args.save_dir:
                    os.makedirs(args.save_dir, exist_ok=True)
                    fig.savefig(os.path.join(args.save_dir, "diffusion.png"), bbox_inches="tight")
                plt.show()
            else:
                # Plot diffusion results class by class for conditional model
                if args.conditional:
                    plt.figure(figsize=(20, 6))
                    plt.suptitle("Conditional diffusion model")
                    for i in range(10):
                        plot_diffusion(configs[0], ax=plt.subplot(1, 10, i + 1), steps=50, idx=i+1, y=torch.tensor([i], device=device, dtype=torch.float32))
                    if args.save_dir:
                        os.makedirs(args.save_dir, exist_ok=True)
                        plt.savefig(os.path.join(args.save_dir, "diffusion_conditional.png"))
                    plt.show()

                # Plot diffusion result for single model
                else:
                    model_columns = 1
                    table_columns = 4
                    fig = plt.figure(figsize=(5 * (model_columns + table_columns), 6))
                    grid = fig.add_gridspec(1, model_columns + table_columns)
                    plot_diffusion(configs[0], ax=fig.add_subplot(grid[0, 0]), steps=50, idx=1)
                    ax1 = fig.add_subplot(grid[0, 1:])
                    plot_model_table(configs, ax1)
                    ax1.set_title("Model configuration")

                    fig.subplots_adjust(hspace=0.15, wspace=0.15)
                    if args.save_dir:
                        os.makedirs(args.save_dir, exist_ok=True)
                        fig.savefig(os.path.join(args.save_dir, "diffusion_single.png"), bbox_inches="tight")
                    plt.show()