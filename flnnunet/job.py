from argparse import ArgumentParser
from typing import cast
import torch
from nvflare import FedJob
from nvflare.app_common.workflows.fedavg import FedAvg
from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor
from nvflare.job_config.api import FedJob
from nvflare.job_config.script_runner import ScriptRunner


def main(n_clients: int, n_ronuds: int):
    train_script = 'src/run.py'
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    job = FedJob('nnUNet')
    persistor_id = job.to_server(PTFileModelPersistor(), "persistor")
    controller = FedAvg(num_clients=n_clients, num_rounds=n_ronuds)
    job.to(controller, 'server')
    for i in range(1, n_clients + 1):
        runner = ScriptRunner(train_script)
        job.to(runner, f'site-{i:d}')

    job.export_job("jobs/job_config")
    #job.simulator_run("jobs/workdir", gpu="0")

if __name__ == "__main__":
    parser = ArgumentParser('flnnunet')
    parser.add_argument('-c', '--clients', type=int)
    parser.add_argument('-r', '--round', type=int)
    args = parser.parse_args()
    main(args.clients, args.round)
