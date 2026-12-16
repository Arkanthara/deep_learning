from torch._dynamo import exc
from PIL import Image
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from CNN import Model as CNNModel
from UNet import Model as UNetModel
from torchmetrics.image.fid import FrechetInceptionDistance
import os
from tqdm.auto import tqdm
import time

from data import load_dataset_and_make_dataloaders

def sample_sigma(n, loc=-1.2, scale=1.2, sigma_min=2e-3, sigma_max=80, device=None):
    return (torch.randn(n, device=device) * scale + loc).exp().clip(sigma_min, sigma_max)

def build_sigma_schedule(steps, rho=7, sigma_min=2e-3, sigma_max=80):
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    sigmas = (max_inv_rho + torch.linspace(0, 1, steps) * (min_inv_rho - max_inv_rho)) ** rho
    return sigmas

def float_to_float(x):
    return (x.clamp(-1, 1).add(1).div(2))

def save_fid_real(fid, dl, device, nb_images=10000):
    image_count = 0
    for y, _ in tqdm(dl.train, desc="Saving FID real images"):
        y = y.to(
            device,
            non_blocking=True,
            memory_format=torch.channels_last,
        )
        real = float_to_float(y)
        if real.shape[1] == 1:
            real = real.repeat(1, 3, 1, 1)
        fid.update(real, real=True)
        image_count += y.shape[0]
        if image_count >= nb_images:
            break
    return fid.state_dict()

def diffusion_step_single(model, x, sigma, sigma_data, y=None):
    cin = c_in(sigma, sigma_data)
    cout = c_out(sigma, sigma_data)
    cskip = c_skip(sigma, sigma_data)
    cnoise = c_noise(sigma)
    with torch.no_grad():
        if y is not None:
            x_pred = model(x * cin, cnoise.expand(x.shape[0]), y)
        else:
            x_pred = model(x * cin, cnoise.expand(x.shape[0]))
    return x_pred, cout, cskip

def diffusion_step(model, x, sigmas, sigma_data, y=None):
    gpu = torch.cuda.is_available()
    device = torch.device('cuda:0' if gpu else 'cpu')

    for i, sigma in enumerate(sigmas):
        with torch.no_grad():
            x_pred, cout, cskip = diffusion_step_single(model, x, sigma, sigma_data, y)
            x_denoised = cskip * x + cout * x_pred
        d = (x - x_denoised) / sigma
        x = x + d * (sigmas[i + 1] - sigma) if i < len(sigmas) - 1 else x - d * sigma
    return x
        

def c_in(sigma, sigma_data):
    return 1 / (sigma**2 + sigma_data**2)**0.5

def c_out(sigma, sigma_data):
    return (sigma * sigma_data) / (sigma**2 + sigma_data**2)**0.5

def c_skip(sigma, sigma_data):
    return sigma_data**2 / (sigma**2 + sigma_data**2)

def c_noise(sigma):
    return torch.log(sigma)/4

if __name__ == "__main__":

    # Arguments from CLI
    parser = argparse.ArgumentParser(description="Diffusion model")

    parser.add_argument("--batch_size", "-b", type = int, default = 256, help = "Batch size. Default: 256")
    parser.add_argument("--nb_blocks", "-n", type = int, default = 15, help = "Number of blocks of the model (only for CNN model). Default: 15")
    parser.add_argument("--noise_channels", type = int, default = 64, help = "Number of channels for adding noise information into the model. Default: 64")
    parser.add_argument("--nb_channels", "-c", type = int, default = 64, help = "Number of channels of the model. Default: 64")
    parser.add_argument("--nb_epochs", "-e", type = int, default = 1000, help = "Number of epochs. Default: 1000")
    parser.add_argument("--dataset_name", type = str, default = "FashionMNIST", choices=["FashionMNIST", "CelebA"], help = "Dataset name. Default: FashionMNIST")
    parser.add_argument("--nb_workers", "-w", type = int, default = 8, help = "Number of workers used by the CPU. Default: 8")
    parser.add_argument("--model", "-m", type = str, help = "Generate an image from the given trained model. Default: None")
    parser.add_argument("--fid_frequency", "-f", type = int, default = 25, help = "FID frequency. Default: 25")
    parser.add_argument("--fid_nb_images", "-i", type = int, default = 10000, help = "Number of images to use for FID computation. Default: 10000")
    parser.add_argument("--kernel_size", "-k", type = int, default = 5, help = "Kernel size for the convolutional layers. Default: 5")
    parser.add_argument("--directory", "-d", type = str, default="models", help="Directory where to save the model and checkpoints. Default: models")
    parser.add_argument("--patience", type = int, default=10, help="Patience for early stopping based on loss (number of epochs without improvement). Default: 10")
    parser.add_argument("--target_fid", type = float, default=10.0, help="Target FID score for early stopping (below this value, training will stop). Default: 10.0")
    parser.add_argument("--use_grad_norm_clip", default=False, action="store_true", help="Use gradient norm clipping to avoid exploding gradients (Really useful for CNN models). Default: False")
    parser.add_argument("--model_type", type=str, default="UNet", choices=["CNN", "UNet"], help="Type of model to use: CNN or UNet. Default: UNet")
    parser.add_argument("--fid_batch_size", type=int, default=256, help="Batch size for FID computation. Default: 256")
    parser.add_argument("--cond_channels", type=int, default=0, help="Number of channels for conditional embedding. If 0, the model is unconditional. Default: 0")
    parser.add_argument("--cond_value", type=int, default=0, help="Condition value for generating images using conditional generation. Default: 0")


    args = parser.parse_args()

    # Detect device
    gpu = torch.cuda.is_available()
    device = torch.device('cuda:0' if gpu else 'cpu')

    # Load dataset
    dl, info = load_dataset_and_make_dataloaders(
        dataset_name=args.dataset_name,
        root_dir="data",
        batch_size=args.batch_size,
        num_workers=args.nb_workers,
        pin_memory=True,
    )
    print(f"Image size: {info.image_size}, channels: {info.image_channels}, sigma_data: {info.sigma_data}, number of classes: {info.num_classes}")

    # Initialize variables
    nb_epochs_finished = 0
    best_loss = float('inf')
    patience_counter = 0

    checkpoint_name = os.path.join(args.directory, f'checkpoint/model_{args.dataset_name}_{args.nb_blocks}_{args.noise_channels}_{args.cond_channels}_{args.nb_channels}_{args.kernel_size}_{"grad_norm_clip" if args.use_grad_norm_clip else "no_grad_norm_clip"}_checkpoint.pt')
    output_name = os.path.join(args.directory, f'model/model_{args.dataset_name}_{args.nb_blocks}_{args.noise_channels}_{args.cond_channels}_{args.nb_channels}_{args.kernel_size}_{"grad_norm_clip" if args.use_grad_norm_clip else "no_grad_norm_clip"}.pt')
    fid_real_name = os.path.join(args.directory, f'fid_real/fid_real_{args.dataset_name}_{args.fid_nb_images}.pt')
    list_losses = []
    sigma_data = info.sigma_data.to(device)
    training_time = 0

    # Generate from model
    if args.model:
        try:
            model_dict = torch.load(args.model, map_location=device, weights_only=False)
            model = model_dict["model"]
            if "cond_channels" in model_dict and "noise_channels" in model_dict and model_dict["cond_channels"] > 0:
                y = torch.tensor([args.cond_value], device=device, dtype=torch.float32)
                print(f"Generating image with class label: {args.cond_value}")
            else:
                y = None
            model.eval()
            sigmas = build_sigma_schedule(steps=50, rho=7).to(device)
            x = torch.randn(1, model_dict["img_channels"], model_dict["img_size"], model_dict["img_size"], device=device) * sigmas[0]
            fake = diffusion_step(model, x, sigmas, model_dict["sigma_data"], y)
            img = float_to_float(fake)
            print(img.shape)
            img = img.mul(255).byte().squeeze(0)
            if img.shape[0] == 1:
                img = img.squeeze(0)
            else:
                img = img.permute(1, 2, 0)
            img = Image.fromarray(img.cpu().numpy())
            img.show()
            exit(0)
        except FileNotFoundError:
            print("No model found, train the model before generating images !")
            exit(1)

    # Initialize model
    if args.model_type == "CNN":
        model = CNNModel(
            image_channels=info.image_channels,
            nb_channels=args.nb_channels,
            nb_blocks=args.nb_blocks,
            cond_channels=args.noise_channels,
            kernel_size=args.kernel_size,
        ).to(device=device, memory_format=torch.channels_last)
    elif args.model_type == "UNet":
        model = UNetModel(
            image_channels=info.image_channels,
            image_size=info.image_size,
            nb_channels=args.nb_channels,
            bottleneck=4,
            cond_channels=args.cond_channels,
            noise_channels=args.noise_channels,
            kernel_size=args.kernel_size,
        ).to(device=device, memory_format=torch.channels_last)
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")
    criterion = nn.MSELoss()
    if args.use_grad_norm_clip:
        print("Using gradient norm clipping")
    optimizer = optim.Adam(model.parameters(), lr=1e-3, fused=True)
    
    # Send model to device
    criterion.to(device)
    model.to(device)


    # Initialize FID
    fid = FrechetInceptionDistance(input_img_size=(info.image_channels, info.image_size, info.image_size), reset_real_features=False, normalize=True).to(device)
    fid.persistent(True)  # Keep the real features in memory to avoid recomputing them every time
    list_fid_scores = []

    # Load existing checkpoint if exists
    try:
        checkpoint = torch.load(checkpoint_name)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        nb_epochs_finished = checkpoint["epoch_finished"]
        list_losses = checkpoint["losses"]
        list_fid_scores = checkpoint["fid_scores"]
        fid_frequency = checkpoint["fid_frequency"]
        training_time = checkpoint["training_time"]
        print(f"Model loaded from checkpoint, with {nb_epochs_finished} epochs finished")
        assert nb_epochs_finished <= args.nb_epochs, "Checkpoint has more epochs than the requested number of epochs"
    except FileNotFoundError:
        print("No checkpoint found, starting from scratch")
    except:
        print("Error loading checkpoint, exiting...")
        exit(1)

    # Precompute Inception Distance on the real images (computed once)
    try:
        fid_real = torch.load(fid_real_name)
        print("FID real images loaded from file")
    except FileNotFoundError:
        print("No FID real images found, computing...")
        fid_real = save_fid_real(fid, dl, device, nb_images=args.fid_nb_images)
        os.makedirs(os.path.dirname(fid_real_name), exist_ok=True)
        torch.save(fid_real, fid_real_name)
        print("FID real images saved to file")
    finally:
        fid.load_state_dict(fid_real)



    # Train model
    for epoch in tqdm(range(nb_epochs_finished, args.nb_epochs), desc="Epochs"):
        epoch_start = time.perf_counter()
        model.train()
        epoch_loss = 0
        image_count = 0
        batches = tqdm(dl.train, desc=f"Epoch {epoch}/{args.nb_epochs}", leave=False)
        for y, z in batches:
            y = y.to(
                device,
                non_blocking=True,
                memory_format=torch.channels_last,
            )
            z = z.to(
                device,
                non_blocking=True,
                dtype=torch.bfloat16,
            ) if args.cond_channels > 0 else None

            # One random noise level per image; the 50-step schedule is for generation.
            sigma = sample_sigma(y.shape[0], device=device)
            sigma_image = sigma.view(-1, 1, 1, 1)
            
            cin = c_in(sigma_image, sigma_data)
            cout = c_out(sigma_image, sigma_data)
            cskip = c_skip(sigma_image, sigma_data)
            cnoise = c_noise(sigma)

            # Noise the image
            x = y + torch.randn_like(y) * sigma_image

            # Denoise the image
            model.zero_grad()
            target = (y - cskip * x) / cout
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                x_pred = model(x * cin, cnoise, z)
                loss = criterion(x_pred, target)
            loss.backward()

            # Clip gradients norm if enabled. Avoids exploding gradients, especially for CNN models.
            if args.use_grad_norm_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # Accumulate loss and image count for averaging
            epoch_loss += loss.detach().item() * y.shape[0]
            image_count += y.shape[0]

        # Update the list of losses and training time
        list_losses.append(epoch_loss / image_count)
        training_time += time.perf_counter() - epoch_start


        # Compute FID. Compute FID every fid_frequency epochs or at the last epoch if reached
        if epoch % args.fid_frequency == 0 or epoch == args.nb_epochs - 1:
            model.eval()
            fid.reset()
            sigmas = build_sigma_schedule(steps=50, rho=7).to(device)
            for i in tqdm(range(0, args.fid_nb_images, args.fid_batch_size), desc="Computing FID"):
                with torch.no_grad():
                    x = torch.randn(args.fid_batch_size, info.image_channels, info.image_size, info.image_size, device=device) * sigmas[0]
                    y = torch.randint(info.num_classes, (args.fid_batch_size, ), device=device, dtype=torch.float32) if args.cond_channels > 0 else None
                    x = diffusion_step(model, x, sigmas, sigma_data, y)
                    fake = float_to_float(x)
                    if fake.shape[1] == 1:
                        fake = fake.repeat(1, 3, 1, 1)
                    fid.update(fake, real=False)
            fid_score = fid.compute()
            list_fid_scores.append(fid_score.item())
            tqdm.write(f"Epoch {epoch}: FID = {fid_score.item():.5f}")


        # Save checkpoint
        tqdm.write(f"Epoch {epoch}: mean loss = {list_losses[epoch]:.5f}")
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch_finished": epoch + 1,
            "losses": list_losses,
            "fid_scores": list_fid_scores,
            "training_time": training_time,
            "fid_frequency": args.fid_frequency,
        }
        os.makedirs(os.path.dirname(checkpoint_name), exist_ok=True)
        torch.save(checkpoint, checkpoint_name)

        # Early stopping based on FID score
        try:
            if fid_score.item() < args.target_fid:
                print(f"Target FID of {args.target_fid} reached at epoch {epoch + 1}, stopping training.")
                break
        except NameError:
            # FID score not computed yet, continue training
            pass

        # Early stopping based on loss
        if list_losses[-1] < best_loss:
            best_loss = list_losses[-1]
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break


    # Save final model
    output = {
        "model": model,
        "epoch_finished": nb_epochs_finished,
        "losses": list_losses,
        "fid_scores": list_fid_scores,
        "fid_frequency": args.fid_frequency,
        "training_time": training_time,
        "sigma_data": sigma_data,
        "dataset_name": args.dataset_name,
        "cond_channels": args.cond_channels,
        "noise_channels": args.noise_channels,
        "nb_channels": args.nb_channels,
        "nb_epochs": args.nb_epochs,
        "nb_blocks": args.nb_blocks,
        "img_channels": info.image_channels,
        "img_size": info.image_size,
        "kernel_size": args.kernel_size,
        "grad_norm_clip": args.use_grad_norm_clip,
        "model_type": args.model_type,
    }
    os.makedirs(os.path.dirname(output_name + f"_{nb_epochs_finished}.pt"), exist_ok=True)
    torch.save(output, output_name)



    
