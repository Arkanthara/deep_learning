# Diffusion models

## Requirements

- uv

> Note: tested on Windows 11. Using WSL is not recommended as it can cause issues since Windows kills the process depending on CPU/RAM/GPU usage. (I haven't tested on Linux, but it should work fine.)

## Installation

Run this command in the same directory as `pyproject.toml`:

```bash
uv sync
```

This will install the required dependencies in a virtual environment.

To activate the virtual environment, run:

```bash
source .venv/bin/activate
```
on Windows:

```bash
.venv\Scripts\activate
```

You can deactivate the virtual environment by running:

```bash
deactivate
```

You are now ready to run the code !

### Python version

If you encounter issues with python version, you can force the python version in the virtual environment by running:

```bash
uv python pin 3.14
```

If the python version is not available, you can install it by running:

```bash
uv python install 3.14
```

## Usage

- `diffusion.py` : contains the code to train and evaluate diffusion models.
- `results.py` : contains the code to generate results and plots for the diffusion models.
- `CNN.py`: contains the CNN model used for the diffusion.
- `UNet.py`: contains the UNet model used for the diffusion.
- `trained_models/`: contains the trained models used for the diffusion.
    - `no_condition/`: contains the trained models for the unconditional diffusion model.
    - `condition/`: contains the trained models for the conditional diffusion model.
    - `celeba/`: contains the trained models for the CelebA dataset.

To get results and plots for the diffusion models, run the following command:

```bash
python results.py -d trained_models/no_condition -cmp
python results.py -d trained_models/condition -cond
python results.py -f trained_models/celeba/model_CelebA_15_64_0_64_3_grad_norm_clip.pt
```

### Training a model

To train a model, run the following command:

```bash
python diffusion.py
```

These are the available arguments for the script:

```
usage: diffusion.py [-h] [--batch_size BATCH_SIZE] [--nb_blocks NB_BLOCKS] [--noise_channels NOISE_CHANNELS] [--nb_channels NB_CHANNELS] [--nb_epochs NB_EPOCHS] [--dataset_name {FashionMNIST,CelebA}] [--nb_workers NB_WORKERS] [--model MODEL] [--fid_frequency FID_FREQUENCY] [--fid_nb_images FID_NB_IMAGES] [--kernel_size KERNEL_SIZE] [--directory DIRECTORY] [--patience PATIENCE]
                    [--target_fid TARGET_FID] [--use_grad_norm_clip] [--model_type {CNN,UNet}] [--fid_batch_size FID_BATCH_SIZE] [--cond_channels COND_CHANNELS] [--cond_value COND_VALUE]

Diffusion model

options:
  -h, --help            show this help message and exit
  --batch_size, -b BATCH_SIZE
                        Batch size. Default: 256
  --nb_blocks, -n NB_BLOCKS
                        Number of blocks of the model (only for CNN model). Default: 15
  --noise_channels NOISE_CHANNELS
                        Number of channels for adding noise information into the model. Default: 64
  --nb_channels, -c NB_CHANNELS
                        Number of channels of the model. Default: 64
  --nb_epochs, -e NB_EPOCHS
                        Number of epochs. Default: 1000
  --dataset_name {FashionMNIST,CelebA}
                        Dataset name. Default: FashionMNIST
  --nb_workers, -w NB_WORKERS
                        Number of workers used by the CPU. Default: 8
  --model, -m MODEL     Generate an image from the given trained model. Default: None
  --fid_frequency, -f FID_FREQUENCY
                        FID frequency. Default: 25
  --fid_nb_images, -i FID_NB_IMAGES
                        Number of images to use for FID computation. Default: 10000
  --kernel_size, -k KERNEL_SIZE
                        Kernel size for the convolutional layers. Default: 5
  --directory, -d DIRECTORY
                        Directory where to save the model and checkpoints. Default: models
  --patience PATIENCE   Patience for early stopping based on loss (number of epochs without improvement). Default: 10
  --target_fid TARGET_FID
                        Target FID score for early stopping (below this value, training will stop). Default: 10.0
  --use_grad_norm_clip  Use gradient norm clipping to avoid exploding gradients (Really useful for CNN models). Default: False
  --model_type {CNN,UNet}
                        Type of model to use: CNN or UNet. Default: UNet
  --fid_batch_size FID_BATCH_SIZE
                        Batch size for FID computation. Default: 256
  --cond_channels COND_CHANNELS
                        Number of channels for conditional embedding. If 0, the model is unconditional. Default: 0
  --cond_value COND_VALUE
                        Condition value for generating images using conditional generation. Default: 0
```

### Generating images from a trained model
To generate images from a trained model, run the following command:

```bash
python diffusion.py --model <path_to_trained_model> # Optional: --cond_value <class_label>
```

## Results

Results and plots for the diffusion models can be generated by this script.

```bash
python results.py -d <path_to_trained_model_directory>
```

These are the available arguments for the script:

```
usage: results.py [-h] [--file FILE] [--directory DIRECTORY] [--compare] [--conditional] [--save_dir SAVE_DIR]

options:
  -h, --help            show this help message and exit
  --file, -f FILE       File path of the model to plot informations (don't support conditional models)
  --directory, -d DIRECTORY
                        Directory where to find the models to plot informations
  --compare, -cmp       Compare CNN and UNet models in the directory. Default: False
  --conditional, -cond  Plot the results of the conditional model. Default: False
  --save_dir, -s SAVE_DIR
                        Directory where to save the plots. If not given, the plots will be displayed but not saved.
```