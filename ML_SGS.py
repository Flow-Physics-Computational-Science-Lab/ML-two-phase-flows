#multinode_olcf.py
from mpi4py import MPI
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import json
import os
from scipy.ndimage import gaussian_filter, uniform_filter
import time
import pandas as pd


import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

import torch.distributed as dist


class SGSDataset(Dataset):
    def __init__(self,file_indices, data_path, metadata):

        self.file_indices = file_indices
        self.data_path = data_path
        self.metadata = metadata
        self.Nx, self.Ny, self.Nz = metadata['global']['Nxyz']
        
        self.x1d = np.unique(np.fromfile(data_path + metadata['global']['grid']['x'], dtype='<f4'))
        self.y1d = np.unique(np.fromfile(data_path + metadata['global']['grid']['y'], dtype='<f4'))
        self.z1d = np.unique(np.fromfile(data_path + metadata['global']['grid']['z'], dtype='<f4'))
        # Load zeroth snapshot for normalization
        X0, Y0 = self._load_single_sample(0)
        self.minX_0 = np.min(X0, axis=(0, 1, 2), keepdims=True)
        self.maxX_0 = np.max(X0, axis=(0, 1, 2), keepdims=True)
        self.minY_0 = np.min(Y0, axis=(0, 1, 2), keepdims=True)
        self.maxY_0 = np.max(Y0, axis=(0, 1, 2), keepdims=True)

    def __len__(self):
        return len(self.file_indices)

    def __getitem__(self, idx):
        data_idx = self.file_indices[idx]
        X, Y = self._load_single_sample(data_idx)

        # Normalize data
        X = (X - self.minX_0) / (self.maxX_0 - self.minX_0)
        Y = (Y - self.minY_0) / (self.maxY_0 - self.minY_0)

        return torch.from_numpy(X).float(), torch.from_numpy(Y).float()

    def _load_single_sample(self, idx):
    # Implementation of data loading and processing
        meta = self.metadata['local'][idx]
        ux = np.fromfile(self.data_path+meta['UX_ms-1 filename'], dtype='<f4').reshape(self.Nx, self.Ny, self.Nz)
        uy = np.fromfile(self.data_path+meta['UY_ms-1 filename'], dtype='<f4').reshape(self.Nx, self.Ny, self.Nz)
        uz = np.fromfile(self.data_path+meta['UZ_ms-1 filename'], dtype='<f4').reshape(self.Nx, self.Ny, self.Nz)
        phi = np.fromfile(self.data_path+meta['PHI filename'], dtype='<f4').reshape(self.Nx, self.Ny, self.Nz)

        # Data processing functions
        def my_filter(var, fw=4):
            filtered = gaussian_filter(var, sigma=np.sqrt(fw**2/12), mode='wrap')
            return filtered[fw//2::fw, fw//2::fw, fw//2::fw]

        X = np.stack([my_filter(ux), my_filter(uy), my_filter(uz), my_filter(phi)], axis=-1).astype(np.float32)

        def compute_flux_based_gradient(dx, dy, dz, f):
            f_fi = 0.5 * (np.roll(f, 1, axis=0) + f)
            dfdx = (np.roll(f_fi, -1, axis=0) - f_fi) / dx
            f_fj = 0.5 * (np.roll(f, 1, axis=1) + f)
            dfdy = (np.roll(f_fj, -1, axis=1) - f_fj) / dy
            f_fk = 0.5 * (np.roll(f, 1, axis=2) + f)
            dfdz = (np.roll(f_fk, -1, axis=2) - f_fk) / dz
            return dfdx, dfdy, dfdz

        def compute_surface_area_density(dx, dy, dz, phi):
            dphidx, dphidy, dphidz = compute_flux_based_gradient(dx, dy, dz, phi)
            dphidxi_mag = np.sqrt(dphidx*dphidx + dphidy*dphidy + dphidz*dphidz)
            return dphidxi_mag

        def dns_to_les_map(A_dns, fw):
            new_shape = (int(256/fw), int(256/fw), int(256/fw))
            A_dns_ds = np.zeros(new_shape, dtype=np.float32)
            for i in range(new_shape[0]):
                for j in range(new_shape[1]):
                    for k in range(new_shape[2]):
                        A_dns_ds[i, j, k] = np.mean(A_dns[fw*i:fw*(i+1),
                                                  fw*j:fw*(j+1),
                                                  fw*k:fw*(k+1)])
            return A_dns_ds
        
        dx = 2*np.pi/self.x1d.size
        dy = 2*np.pi/self.y1d.size
        dz = 2*np.pi/self.z1d.size

        A_dns = compute_surface_area_density(dx, dy, dz, phi)
        fw = 4
        A_dns_downsampled = dns_to_les_map(A_dns, fw)

        dx_new = fw * dx
        dy_new = fw * dy
        dz_new = fw * dz
        A_les = compute_surface_area_density(dx_new, dy_new, dz_new, my_filter(phi))
        A = A_dns_downsampled - A_les
        Y = np.expand_dims(A, axis=-1).astype(np.float32)

        return X, Y
    

class Encoder(nn.Module):
    def __init__(self, in_channels=4, base_channels=8):
        super().__init__()
        self.initial_conv = nn.Conv3d(in_channels, base_channels, 3, padding=1)
        self.res_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(base_channels, base_channels, 3, padding=1),
                nn.ReLU(),
                nn.Conv3d(base_channels, base_channels, 3, padding=1)
            ) for _ in range(12)
        ])
        self.downsample = nn.Sequential(
            nn.Conv3d(base_channels, base_channels*2, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv3d(base_channels*2, base_channels*4, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv3d(base_channels*4, base_channels*4, 3, stride=2, padding=1),
        )

    def forward(self, x):
        x = x.permute(0, 4, 1, 2, 3)
        x = F.relu(self.initial_conv(x))
        residual = x
        for block in self.res_blocks:
            x = block(x) + x
        x = self.downsample(x + residual)
        return x

class Decoder(nn.Module):
    def __init__(self, out_channels=1, base_channels=8):
        super().__init__()
        self.upsample = nn.Sequential(
            nn.ConvTranspose3d(base_channels*4, base_channels*2, 3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose3d(base_channels*2, base_channels, 3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose3d(base_channels, base_channels, 3, stride=2, padding=1, output_padding=1),
        )
        self.res_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(base_channels, base_channels, 3, padding=1),
                nn.ReLU(),
                nn.Conv3d(base_channels, base_channels, 3, padding=1)
            ) for _ in range(12)
        ])
        self.final_conv = nn.Conv3d(base_channels, out_channels, 3, padding=1)

    def forward(self, x):
        x = self.upsample(x)
        residual = x
        for block in self.res_blocks:
            x = block(x) + x
        x = self.final_conv(x + residual)
        return x.permute(0, 2, 3, 4, 1)

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
    def forward(self, x):
        return self.decoder(self.encoder(x))

class Trainer:
    def __init__(self, model, train_data, optimizer, save_every, snapshot_path, local_rank, global_rank, val_data=None, test_data=None):
        self.local_rank = local_rank
        self.global_rank = global_rank
        self.model = DDP(model.to(local_rank), device_ids=[local_rank])
        self.train_data = train_data
        self.val_data = val_data
        self.test_data = test_data
        self.optimizer = optimizer
        self.save_every = save_every
        self.epochs_run = 0
        self.snapshot_path = snapshot_path

        if os.path.exists(snapshot_path):
            if self.global_rank == 0:
                print("Loading Snapshot")
            self._load_snapshot(snapshot_path)

    def _load_snapshot(self,snapshot_path):
        loc = f"cuda:{self.local_rank}"
        snapshot = torch.load(self.snapshot_path, map_location=loc)
        self.model.module.load_state_dict(snapshot["MODEL_STATE"])
        self.optimizer.load_state_dict(snapshot["OPTIMIZER_STATE"])
        self.epochs_run = snapshot["EPOCHS_RUN"]
        if self.global_rank == 0:
            print(f"Resuming training from epoch {self.epochs_run}")

    def _save_snapshot(self, epoch):
        if self.global_rank == 0:
            snapshot = {
                "MODEL_STATE": self.model.module.state_dict(),
                "OPTIMIZER_STATE": self.optimizer.state_dict(),
                "EPOCHS_RUN": epoch,
            }
            torch.save(snapshot, self.snapshot_path)
            print(f"Epoch {epoch} | Snapshot saved")
    

    def _run_batch(self, x, y):
        self.optimizer.zero_grad()
        pred = self.model(x)
        loss = F.mse_loss(pred, y)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def _run_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        self.train_data.sampler.set_epoch(epoch)
        for x, y in self.train_data:
            x = x.to(self.local_rank)
            y = y.to(self.local_rank)
            total_loss += self._run_batch(x, y)

        # Average loss for this GPU
        avg_loss = total_loss / len(self.train_data)

        # Average loss across all GPUs
        avg_loss_tensor  = torch.tensor(avg_loss, device=self.local_rank)
        dist.all_reduce(avg_loss_tensor, op=dist.ReduceOp.SUM)
        avg_loss_tensor /= dist.get_world_size()


        if self.global_rank == 0:
            print(f"Epoch {epoch} | Train Loss: {avg_loss_tensor.item():.4e}")

    def _run_validation_epoch(self, epoch, loader, phase="Validation"):
        self.model.eval()
        total_loss = 0.0
        loader.sampler.set_epoch(epoch)
        with torch.no_grad():
            for x, y in loader:
                x = x.to(self.local_rank)
                y = y.to(self.local_rank)
                pred = self.model(x)
                loss = F.mse_loss(pred, y)
                total_loss += loss.item()

        # Average loss for this GPU
        avg_loss = total_loss / len(loader)

        # Average loss across all GPUs
        avg_loss_tensor  = torch.tensor(avg_loss, device=self.local_rank)
        dist.all_reduce(avg_loss_tensor, op=dist.ReduceOp.SUM)
        avg_loss_tensor /= dist.get_world_size()


        if self.global_rank == 0:
            print(f"Epoch {epoch} | Validation Loss: {avg_loss_tensor.item():.4e}")
        return avg_loss_tensor.item()

    def train(self, max_epochs):
        for epoch in range(self.epochs_run, max_epochs):
            self._run_epoch(epoch)
            if self.val_data is not None:
                self._run_validation_epoch(epoch, self.val_data, phase="Validation")
            if self.local_rank == 0 and epoch % self.save_every == 0:
                self._save_snapshot(epoch)

    def test(self):
        if self.test_data is None:
            if self.global_rank == 0:
                print("No test data provided.")
            return
        test_loss = self._run_validation_epoch(0, self.test_data, phase="Test")
        if self.global_rank == 0:
            print(f"Test Loss: {test_loss:.4e}")


def main(save_every: int, total_epochs: int, batch_size: int, local_rank: int, global_rank: int):
   
    # Load data
    new_dir = "/lustre/orion/tur147/scratch/anirbanfpcs/SGS_ML/sgs-area/"
    try:
        os.chdir(new_dir)
        # print(f"New directory: {os.getcwd()}")
    except FileNotFoundError:
        print("Error: That directory does not exist")
    except PermissionError:
        print("Error: You do not have permissions to change to that directory")
    except Exception as e:
        print(f"An error occurred: {e}")
        
    data_subdir = os.popen('ls input/').read().split('\n')[0] + '/'
    data_path = os.path.join('./input/', data_subdir)
    
    with open(data_path + 'info.json') as f:
        metadata = json.load(f)

    # Setting up the dataset
    train_indices = np.arange(160)
    val_indices = np.arange(160,180)
    test_indices = np.arange(180,200)

    train_dataset = SGSDataset(train_indices, data_path, metadata)
    val_dataset = SGSDataset(val_indices, data_path, metadata)
    test_dataset = SGSDataset(test_indices, data_path, metadata)


    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,pin_memory=True,
        shuffle=False,
        sampler=DistributedSampler(train_dataset)
    )

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size,pin_memory=True,
        shuffle=False,
        sampler=DistributedSampler(val_dataset)
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size,pin_memory=True,
        shuffle=False,
        sampler=DistributedSampler(test_dataset)
    )


    
    # Model and optimizer
    model = Autoencoder()
    optimizer = torch.optim.Adam(model.parameters(), lr = 5e-4)

    trainer = Trainer(model=model, train_data=train_loader, optimizer=optimizer, save_every=save_every, snapshot_path="sgs_snapshot.pt", 
                      local_rank=local_rank, global_rank=global_rank,
                      val_data=val_loader,test_data=test_loader)

    trainer.train(total_epochs)

    # Test
    trainer.test()

    dist.destroy_process_group()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='simple distributed training job')
    parser.add_argument('total_epochs', type=int, help='Total epochs to train the model')
    parser.add_argument('save_every', type=int, help='How often to save a snapshot')
    parser.add_argument('--batch_size', default=32, type=int, help='Input batch size on each device (default: 32)')
    parser.add_argument("--master_addr", type=str, required=True)
    parser.add_argument("--master_port", type=str, required=True)

    args = parser.parse_args()

    num_gpus_per_node = torch.cuda.device_count()
    # print ("num_gpus_per_node = " + str(num_gpus_per_node), flush=True)

    comm = MPI.COMM_WORLD
    world_size = comm.Get_size()
    global_rank = rank = comm.Get_rank()
    local_rank = int(rank) % int(num_gpus_per_node) # local_rank and device are 0 when using 1 GPU per task
    backend = None
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RANK'] = str(global_rank)
    os.environ['LOCAL_RANK'] = str(local_rank)
    os.environ['MASTER_ADDR'] = str(args.master_addr)
    os.environ['MASTER_PORT'] = str(args.master_port)
    os.environ['NCCL_SOCKET_IFNAME'] = 'hsn0'

    dist.init_process_group(
        backend="nccl",
        #init_method="tcp://{}:{}".format(args.master_addr, args.master_port),
        init_method='env://',
        rank=rank,
        world_size=world_size,
    )

    torch.cuda.set_device(local_rank)

    main(args.save_every, args.total_epochs, args.batch_size, local_rank, global_rank)
