from mpi4py import MPI
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import numpy as np
import json
import os
import time

import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

import torch.distributed as dist


class SGSDataset(Dataset):
    def __init__(self,file_indices):

        self.file_indices = file_indices
        X0, Y0, A0, L = self._load_single_sample(0)
        self.minX_0 = np.min(X0, axis=(0, 1, 2), keepdims=True)
        self.maxX_0 = np.max(X0, axis=(0, 1, 2), keepdims=True)
        self.minY_0 = np.min(Y0, axis=(0, 1, 2), keepdims=True)
        self.maxY_0 = np.max(Y0, axis=(0, 1, 2), keepdims=True)
        self.minA_0 = np.min(A0, axis=(0, 1, 2), keepdims=True)
        self.maxA_0 = np.max(A0, axis=(0, 1, 2), keepdims=True)

    def __len__(self):
        return len(self.file_indices)

    def __getitem__(self, idx):
        data_idx = self.file_indices[idx]
        X, Y, A, L = self._load_single_sample(data_idx)

        X = (X - self.minX_0) / (self.maxX_0 - self.minX_0)
        Y = (Y - self.minY_0) / (self.maxY_0 - self.minY_0)
        A = (A - self.minY_0) / (self.maxY_0 - self.minY_0)

        return torch.from_numpy(X).float(), torch.from_numpy(Y).float(), torch.from_numpy(A).float(),torch.from_numpy(L).float()

    def _load_single_sample(self, idx):
        X = np.load('/ccs/home/anirbanfpcs/proj-work/anirban/high_We/data32/X' + str(idx) + '.npy')
        Y = np.load('/ccs/home/anirbanfpcs/proj-work/anirban/high_We/data32/Y' + str(idx) + '.npy')[:,:,:,3]
        A = np.load('/ccs/home/anirbanfpcs/proj-work/anirban/high_We/data32/A' + str(idx) + '.npy')
        L = np.load('/ccs/home/anirbanfpcs/proj-work/anirban/high_We/data32/L' + str(idx) + '.npy')
        Y = np.expand_dims(Y, axis=-1)
        A = np.expand_dims(A, axis=-1)

        return X, Y, A, L
    

class Encoder(nn.Module):
    def __init__(self, in_channels=4, base_channels=16):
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
    def __init__(self, out_channels=1, base_channels=16):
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
    

    def _run_batch(self, x, y, a, l):
        self.optimizer.zero_grad()
        pred = self.model(x)
        data_loss = F.mse_loss(pred, y)
        if l.dim() == 4:
            l = l.unsqueeze(-1)
        
        diff = (pred - a)**2
        physics_loss = (diff*l).mean()
        loss = data_loss + 0.01*physics_loss
        loss.backward()
        self.optimizer.step()
        return data_loss.item(), physics_loss.item(), loss.item()

    def _run_epoch(self, epoch):
        self.model.train()
        total_data_loss = 0.0
        total_physics_loss = 0.0
        total_loss = 0.0
        self.train_data.sampler.set_epoch(epoch)
        for x, y, a, l in self.train_data:
            x = x.to(self.local_rank)
            y = y.to(self.local_rank)
            a = a.to(self.local_rank)
            l = l.to(self.local_rank)

            d_loss, p_loss, t_loss = self._run_batch(x, y, a, l)
            total_data_loss += d_loss
            total_physics_loss += p_loss
            total_loss += t_loss

        avg_data_loss = total_data_loss / len(self.train_data)
        avg_physics_loss = total_physics_loss / len(self.train_data)
        avg_loss = total_loss / len(self.train_data)
        
        metrics = torch.tensor([avg_data_loss, avg_physics_loss, avg_loss], device=self.local_rank)
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        metrics /= dist.get_world_size()

        if self.global_rank == 0:
            print(f"Epoch {epoch} | Data Loss: {metrics[0].item():.4e} | Physics Loss: {metrics[1].item():.4e} | Total: {metrics[2].item():.4e}")

    def _run_validation_epoch(self, epoch, loader, phase="Validation"):
        self.model.eval()
        total_loss = 0.0
        loader.sampler.set_epoch(epoch)
        with torch.no_grad():
            for x, y, a, l in loader:
                x = x.to(self.local_rank)
                y = y.to(self.local_rank)
                a = a.to(self.local_rank)
                l = l.to(self.local_rank)
                pred = self.model(x)
                loss = F.mse_loss(pred, y)
                total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        avg_loss_tensor  = torch.tensor(avg_loss, device=self.local_rank)
        dist.all_reduce(avg_loss_tensor, op=dist.ReduceOp.SUM)
        avg_loss_tensor /= dist.get_world_size()


        if self.global_rank == 0 and phase == "Validation":
            print(f"Epoch {epoch} | Validation Loss: {avg_loss_tensor.item():.4e}")

        return avg_loss_tensor.item()

    def train(self, max_epochs):
        for epoch in range(self.epochs_run, max_epochs):
            start = time.perf_counter()

            self._run_epoch(epoch)
            if self.val_data is not None:
                self._run_validation_epoch(epoch, self.val_data, phase="Validation")
            if self.local_rank == 0 and epoch % self.save_every == 0:
                self._save_snapshot(epoch)
            
            elapsed = time.perf_counter() - start
            if self.global_rank == 0:
                print(f"Epoch {epoch} | Time: {elapsed:.4e}")

    def test(self):
        if self.test_data is None:
            if self.global_rank == 0:
                print("No test data provided.")
            return
        test_loss = self._run_validation_epoch(0, self.test_data, phase="Test")
        if self.global_rank == 0:
            print(f"Test Loss: {test_loss:.4e}")


def main(save_every: int, total_epochs: int, batch_size: int, local_rank: int, global_rank: int):    

    val_indices = np.arange(710, 785)

    test_indices = np.arange(830, 905)

    train_part_1 = np.arange(0, 250)
    train_part_2 = np.arange(350, 600)
    train_part_3 = np.arange(950, 1200)

    train_indices = np.concatenate((train_part_1, train_part_2, train_part_3))

    train_dataset = SGSDataset(train_indices)
    val_dataset = SGSDataset(val_indices)
    test_dataset = SGSDataset(test_indices)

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


    model = Autoencoder()
    optimizer = torch.optim.Adam(model.parameters(), lr = 5e-4)

    trainer = Trainer(model=model, train_data=train_loader, optimizer=optimizer, save_every=save_every, snapshot_path="sgs_snapshot.pt", 
                      local_rank=local_rank, global_rank=global_rank,
                      val_data=val_loader,test_data=test_loader)

    trainer.train(total_epochs)

    trainer.test()

    dist.destroy_process_group()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='simple distributed training job')
    parser.add_argument('total_epochs', type=int, help='Total epochs to train the model')
    parser.add_argument('save_every', type=int, help='How often to save a snapshot')
    parser.add_argument('--batch_size', default=160, type=int, help='Input batch size on each device')
    parser.add_argument("--master_addr", type=str, required=True)
    parser.add_argument("--master_port", type=str, required=True)

    args = parser.parse_args()

    num_gpus_per_node = torch.cuda.device_count()

    comm = MPI.COMM_WORLD
    world_size = comm.Get_size()
    global_rank = rank = comm.Get_rank()
    local_rank = int(rank) % int(num_gpus_per_node)
    backend = None
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RANK'] = str(global_rank)
    os.environ['LOCAL_RANK'] = str(local_rank)
    os.environ['MASTER_ADDR'] = str(args.master_addr)
    os.environ['MASTER_PORT'] = str(args.master_port)
    os.environ['NCCL_SOCKET_IFNAME'] = 'hsn0'

    dist.init_process_group(
        backend="nccl",
        init_method='env://',
        rank=rank,
        world_size=world_size,
    )

    torch.cuda.set_device(local_rank)

    main(args.save_every, args.total_epochs, args.batch_size, local_rank, global_rank)
