import json
from typing import cast
from nnunetv2.training.nnUNetTrainer import nnUNetTrainer
import torch
from nvflare import client
from nnunetv2.run.run_training import run_training


def run():
    config_script = './config.json'

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args = json.load(open(config_script))
    trainer = cast(nnUNetTrainer.nnUNetTrainer,
                   run_training(args['dataset_name_or_id'], args['configuration'], args['fold'], args['trainer'],
                                args['plan'], continue_training=args['is_continue'], return_trainer=True))
    client.init()
    while client.is_running():
        input_model = cast(client.FLModel, client.receive())
        task = client.api.get_task_name()
        if task == "get_weights":
            print("Initial model weights sent to the server.")
            trainer = cast(nnUNetTrainer.nnUNetTrainer,
                           run_training(args['dataset_name_or_id'], args['configuration'], args['fold'],
                                        args['trainer'], args['plan'], continue_training=args['is_continue'],
                                        return_trainer=True))
            output_model = client.FLModel(params=cast(torch.nn.Module, trainer.network).state_dict())
            client.send(output_model)
        elif task == 'train':
            cast(torch.nn.Module, trainer.network).load_state_dict(input_model.params)
            trainer.run_federated_train_round()
            metrics = {}
            for log_key, (metric_key, default) in {'train_loss': ('loss', 0.0), 'val_loss': ('val_loss', 0.0),
                                                   'dice_per_class_or_region': ('dice', 0.0)}.items():
                metrics[metric_key] = trainer.logger.my_fantastic_logging.get(log_key, default)
            output_model = client.FLModel(params=cast(torch.nn.Module, trainer.network).state_dict(), metrics=metrics)
            client.send(output_model)
        else:
            print(f"Unknown task {task} received. Skipping...")


if __name__ == "__main__":
    run()
