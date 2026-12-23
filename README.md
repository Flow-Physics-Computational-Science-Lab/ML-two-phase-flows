# Machine learning models for subgrid interfacial area in two-phase flows

Research code accompanying the paper:

**Machine learning models for subgrid interfacial area in two-phase flows**  
Anirban Bhattacharjee, Luis H. Hatashita, and Suhas S. Jain  
Center for Multiphase Flow Research, Georgia Institute of Technology  
*Physical Review Fluids* (accepted for publication)

## Overview

This work develops data-driven and physics-regularized machine learning models for predicting subgrid interfacial area density in two-phase homogeneous isotropic turbulence. A three-dimensional residual convolutional autoencoder maps resolved velocity and volume-fraction fields to the subgrid interfacial area density. The physics-regularized model incorporates an analytical closure based on fractal theory through an additional masked loss term.

The study investigates two regimes: a low-Weber-number, corrugation-dominated regime and a high-Weber-number, fragmentation-dominated regime. The same model architecture is used in both regimes.

## Model

- Input: resolved velocity components and volume fraction, with dimensions `32 × 32 × 32 × 4`.
- Output: subgrid interfacial area density, with dimensions `32 × 32 × 32 × 1`.
- Encoder bottleneck: `4 × 4 × 4 × 64`.
- Twelve residual blocks each in the encoder and decoder.
- 590,689 trainable parameters.

The training objective combines the mean-squared prediction error with a masked mean-squared error relative to the analytical fractal closure:

```math
\mathcal{L} =
\mathrm{MSE}(\delta^{\prime}_{\mathrm{pred}}, \delta^{\prime}_{\mathrm{true}})
+ \lambda_f \left\langle M(\delta^{\prime}_{\mathrm{pred}}-\delta^{\prime}_f)^2 \right\rangle
```

Here, the analytical target $\delta'_f$ is calculated using Eq. (15) of the paper, and the mask $M$ equals one where the DNS-derived subgrid interfacial area density is positive and zero elsewhere. Setting $\lambda_f=0$ recovers the purely data-driven loss.

## Requirements

- Python 3
- PyTorch with GPU support (CUDA or ROCm, as appropriate)
- NumPy
- mpi4py and a compatible MPI installation

Install the Python dependencies in an environment configured for your GPU and MPI system:

```bash
pip install numpy mpi4py
```

Install the appropriate PyTorch build for your system. The training script uses PyTorch DistributedDataParallel (DDP) with the NCCL backend (RCCL on compatible ROCm systems).

## Computational Environment

The machine learning models presented in this work were trained on Frontier at the Oak Ridge Leadership Computing Facility (OLCF), Oak Ridge National Laboratory (ORNL), using AMD Instinct MI250X GPUs.

The training implementation uses PyTorch DistributedDataParallel (DDP) with MPI for distributed GPU training. System-specific paths and network interface settings may need to be modified when running the code on other computing platforms.

## Data preparation

The training script expects preprocessed NumPy arrays generated from direct numerical simulation (DNS) data. For each snapshot index `i`, the following files are required:

| File | Contents | Shape |
| --- | --- | --- |
| `Xi.npy` | Resolved velocity components and volume fraction | `(32, 32, 32, 4)` |
| `Yi.npy` | Target fields; subgrid interfacial area density is channel 3 (zero-based) | `(32, 32, 32, 4)` |
| `Ai.npy` | Analytical fractal estimate of subgrid interfacial area density | `(32, 32, 32)` |
| `Li.npy` | Binary mask for physics regularization | `(32, 32, 32)` |

The resolved fields are obtained by Gaussian filtering and downsampling DNS fields. The DNS interfacial area density is volume-averaged onto the coarse grid, and the resolved interfacial area density is subtracted to obtain the ground-truth subgrid quantity. See Section III and Appendix A of the paper for the preprocessing methodology.

The downsampling factor is 4 for the low-Weber-number DNS (`128³`) and 8 for the high-Weber-number DNS (`256³`). Channel-wise min-max normalization uses reference training snapshot 0. The DNS target and analytical fractal estimate use the same target normalization constants.

This repository provides the training implementation; preprocessed datasets and trained checkpoints are not included in the script.

## Training

Clone the repository:

```bash
git clone https://github.com/Flow-Physics-Computational-Science-Lab/ML-two-phase-flows.git
cd ML-two-phase-flows
```

Before running `ML_SGS.py`:

1. Set the dataset paths in `SGSDataset._load_single_sample()` to the location of your preprocessed arrays.
2. Set the training, validation and test indices in `main()` for the desired regime.
3. Set the regularization weight in `Trainer._run_batch()`. The supplied high-Weber-number configuration uses `0.01`; set it to `0.0` for the data-driven model.
4. Configure the distributed launcher and network interface for your system. The original script was run on Frontier and sets `NCCL_SOCKET_IFNAME` to `hsn0`; remove or adjust this setting on other systems.

The script uses the Adam optimizer with a learning rate of `5e-4`. The models in the paper were trained for 4,000 epochs, using 750 training, 75 validation and 75 test snapshots per regime.

For example, after adapting the network setting, a single-GPU MPI launch can be issued as follows (batch size shown is illustrative):

```bash
mpiexec -n 1 python ML_SGS.py 4000 100 --batch_size 1 \
    --master_addr 127.0.0.1 --master_port 29500
```

The positional arguments specify the total number of epochs and checkpoint interval. Use the appropriate launcher, GPU allocation, and per-device batch size for your HPC environment. The script automatically resumes from `sgs_snapshot.pt` if that file exists; use a separate working directory or checkpoint filename for each experiment.

## Citation

If you use this code in your research, please cite:

Anirban Bhattacharjee, Luis H. Hatashita, and Suhas S. Jain,  
“Machine learning models for subgrid interfacial area in two-phase flows,”  
*Physical Review Fluids* (accepted for publication).
