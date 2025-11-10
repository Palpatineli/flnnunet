from argparse import ArgumentParser
from typing import cast
import json
import torch
from torch.nn import Module
from nnunetv2.training.nnUNetTrainer import nnUNetTrainer
from nnunetv2.run.run_training import run_training
from nvflare.app_common.workflows.fedavg import FedAvg
from nvflare.app_common.workflows.initialize_global_weights import InitializeGlobalWeights
from nvflare.job_config.api import FedJob
from nvflare.job_config.script_runner import ScriptRunner


def main(n_clients: int, n_ronuds: int):
    train_script = './run.py'
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    job = FedJob('nnUNet')
    server_controllers = [
        InitializeGlobalWeights('get_weights'),
        FedAvg(num_clients=n_clients, num_rounds=n_ronuds)
    ]

    job.to(server_controllers, 'server')
    job.to(ScriptRunner(train_script), 'client')

    # job.export_job("/tmp/nvflare/jobs/job_config")
    job.simulator_run("/tmp/nvflare/jobs/workdir", gpu="0")

if __name__ == "__main__":
    parser = ArgumentParser('flnnunet')
    parser.add_argument('-c', '--clients', type=int)
    parser.add_argument('-r', '--round', type=int)
    args = parser.parse_args()
    main(args.clients, args.round)
