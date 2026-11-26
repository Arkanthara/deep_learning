from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from model import Model
from torchmetrics.image.fid import FrechetInceptionDistance
import os
from tqdm.auto import tqdm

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

def diffusion_step_single(model, x, sigma, sigma_data):
    cin = c_in(sigma, sigma_data)
    cout = c_out(sigma, sigma_data)
    cskip = c_skip(sigma, sigma_data)
    cnoise = c_noise(sigma)
    with torch.no_grad():
        x_pred = model(x * cin, cnoise.expand(x.shape[0]))
    return x_pred, cout, cskip

def diffusion_step(model, x, sigmas, sigma_data):
    gpu = torch.cuda.is_available()
    device = torch.device('cuda:0' if gpu else 'cpu')

    for i, sigma in enumerate(sigmas):
        with torch.no_grad():
            x_pred, cout, cskip = diffusion_step_single(model, x, sigma, sigma_data)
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

    gpu = torch.cuda.is_available()
    device = torch.device('cuda:0' if gpu else 'cpu')
    dataset_name = 'CelebA'
    batch_size = 64
    num_blocks = 50
    cond_channels = 64
    nb_channels = 64
    nb_epochs = 100
    nb_epochs_finished = 0

    checkpoint_name = f'model_{dataset_name}_{num_blocks}_{cond_channels}_{nb_channels}_{nb_epochs}_checkpoint.pth'
    
    # torch.set_num_threads(4)
    # torch.backends.cudnn.benchmark = True

    dl, info = load_dataset_and_make_dataloaders(
        dataset_name=dataset_name,
        root_dir="data",
        batch_size=batch_size,
        num_workers=8,
        pin_memory=True,
    )
    print(f"Image size: {info.image_size}, channels: {info.image_channels}, sigma_data: {info.sigma_data}")

    model = Model(
        image_channels=info.image_channels,
        nb_channels=nb_channels,
        num_blocks=num_blocks,
        cond_channels=cond_channels,
    ).to(device=device, memory_format=torch.channels_last)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, fused=True)
    sigma_data = info.sigma_data.to(device)


    list_losses = torch.zeros(nb_epochs, device=device)
    fid_frequency = 10
    list_fid_scores = torch.zeros(int(nb_epochs / fid_frequency), device=device)

    try:
        checkpoint = torch.load(checkpoint_name)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        nb_epochs_finished = checkpoint["epoch_finished"]
        list_losses = checkpoint["losses"]
        list_fid_scores = checkpoint["fid_scores"]
        print(f"Model loaded from checkpoint, with {nb_epochs_finished + 1} epochs finished")
    except FileNotFoundError:
        print("No checkpoint found, starting from scratch")
    except:
        print("Error loading checkpoint, exiting...")
        exit(1)

    criterion.to(device)
    model.to(device)
    sigma_data = info.sigma_data.to(device)
    fid = FrechetInceptionDistance(input_img_size=(info.image_channels, info.image_size, info.image_size), reset_real_features=False, normalize=True).to(device)
    fid.persistent(True)  # Keep the real features in memory to avoid recomputing them every time

    nb_images_fid = 1000

    try:
        fid_real = torch.load(f'fid_real_{dataset_name}_{nb_images_fid}.pth')
        print("FID real images loaded from file")
    except FileNotFoundError:
        print("No FID real images found, computing...")
        fid_real = save_fid_real(fid, dl, device, nb_images=nb_images_fid)
        torch.save(fid_real, f'fid_real_{dataset_name}_{nb_images_fid}.pth')
        print("FID real images saved to file")
    finally:
        fid.load_state_dict(fid_real)

    for epoch in tqdm(range(nb_epochs_finished, nb_epochs), desc="Epochs"):
        model.train()
        epoch_loss = torch.zeros((), device=device)
        epoch_fid = torch.zeros((), device=device)
        image_count = 0
        batches = tqdm(dl.train, desc=f"Epoch {epoch + 1}/{nb_epochs}", leave=False)
        for y, _ in batches:
            y = y.to(
                device,
                non_blocking=True,
                memory_format=torch.channels_last,
            )
            # One random noise level per image; the 50-step schedule is for generation.
            sigma = sample_sigma(y.shape[0], device=device)
            sigma_image = sigma.view(-1, 1, 1, 1)
            x = y + torch.randn_like(y) * sigma_image
            cin = c_in(sigma_image, sigma_data)
            cout = c_out(sigma_image, sigma_data)
            cskip = c_skip(sigma_image, sigma_data)
            cnoise = c_noise(sigma)

            model.zero_grad()
            target = (y - cskip * x) / cout
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                x_pred = model(x * cin, cnoise)
                loss = criterion(x_pred, target)
            loss.backward()
            optimizer.step()
            # Keep accumulation on the GPU; transfer one scalar per epoch.
            epoch_loss += loss.detach() * y.shape[0]
            image_count += y.shape[0]

        list_losses[epoch] = epoch_loss / image_count

        tqdm.write(f"Epoch {epoch + 1}: mean loss = {list_losses[epoch].item():.5f}")
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch_finished": epoch,
            "losses": list_losses,
            "fid_scores": list_fid_scores,
        }
        torch.save(checkpoint, checkpoint_name)
        # Compute FID
        if epoch % 10 == 0:
            model.eval()
            # Load fid_real from file to avoid recomputing it every time
            fid.reset()
            for i in tqdm(range(0, nb_images_fid, batch_size), desc="Computing FID"):
                with torch.no_grad():
                    sigmas = build_sigma_schedule(steps=50, rho=7).to(device)
                    x = torch.randn(batch_size, info.image_channels, info.image_size, info.image_size, device=device) * sigmas[0]
                    x = diffusion_step(model, x, sigmas, sigma_data)
                    fake = float_to_float(x)
                    if fake.shape[1] == 1:
                        fake = fake.repeat(1, 3, 1, 1)
                    fid.update(fake, real=False)
            fid_score = fid.compute()
            list_fid_scores[epoch // fid_frequency] = fid_score
            tqdm.write(f"Epoch {epoch}: FID = {fid_score.item():.5f}")
    torch.save(model, f'model_{dataset_name}_{num_blocks}_{cond_channels}_{nb_channels}_{nb_epochs}.pt')

    model.eval()
    sigmas = build_sigma_schedule(steps=50, rho=7).to(device)
    x = torch.randn(1, info.image_channels, info.image_size, info.image_size, device=device) * sigmas[0]
    fake = diffusion_step(model, x, sigmas, sigma_data)
    img = float_to_float(fake)
    print(img.shape)
    img = img.mul(255).byte().squeeze(0)
    if img.shape[0] == 1:
        img = img.squeeze(0)
    else:
        img = img.permute(1, 2, 0)
    img = Image.fromarray(img.cpu().numpy())
    img.show()

    
