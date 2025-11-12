import argparse
import os
import time
import torch
import wandb

from client import Client
from data_manager import get_dm_class
from server import Server
from utils import select_participants, set_random_seeds


def parse_args():
    parser = argparse.ArgumentParser(description='Federated Learning System')

    parser.add_argument('--num_clients', type=int, required=True, help='Total number of clients (nodes)')
    parser.add_argument('--num_participants', type=int, help='Number of clients participating in a communication round')
    parser.add_argument('--participants_ratio', type=float, help='The ratio of clients participating in a communication round')
    parser.add_argument('--communication_rounds', type=int, required=True, help='Number of communications to perform')
    parser.add_argument('--inner_loop', type=int, default=-1, help='Number of steps between communications')
    parser.add_argument('--inner_epoch', type=int, default=-1, help='Number of epochs between communications')
    parser.add_argument('--model', type=str, required=True,
                        choices=["roberta-base", "cnn_feddisco", "resnet18_feddisco", "logreg_fednl", "vgg16"], help='Model architecture')
    parser.add_argument('--pretrained', default=False, action=argparse.BooleanOptionalAction, help='Whether to use pretrained model')
    parser.add_argument('--dataset', nargs='+', type=str, required=True,
                        help='Datasets to train on. [cifar10, cifar100, fashion_mnist, ham10000, a1a, a9a, w7a, w8a, phishing, madelon]')
    parser.add_argument('--data_dist_strategy', type=str, default="default",
                        choices=["default", "even", "random", "mnli_scale", "glue_ratio"],
                        help='Data distribution strategy. even: distribute evenly, \
                        mnli_scale: scale down the num of whole train data to the num of mnli data, \
                        glue_ratio: distribute so that ratio of the num of data on each node matches ratio of num of data of 8 glue tasks')
    parser.add_argument('--train_data_imb_rho', type=float, default=1.0, help='Imbalance factor for training data. Default is balanced')
    parser.add_argument('--dirichlet_alpha', type=float, default=-1,
                        help='Specify to control non-iid degree (lower is more non-iid). Default is iid')
    parser.add_argument('--algorithm', type=str, default="fedavg",
                        choices=["fedavg", "fedavgm", "fedprox", "scaffold", "regmean", "fedadam", "ltda",
                                 "feddisco", "fedlaw", "fedfish", "fedsophia", "kfac", "newton", "fednl", "fednew", "fedns"], help='FL Algorithm')
    parser.add_argument('--client_opt', type=str, default="sgd", help='Client optimizer')
    parser.add_argument('--weighted_aggregation', default=True, action=argparse.BooleanOptionalAction,
                        help='Whether to use weighted aggregation with num of data')
    parser.add_argument('--logreg_lambda', type=float, default=0.0, help='Regularization parameter for logistic regression')
    parser.add_argument('--logreg_init_sigma', type=float, default=-1.0,
                        help='Initial parameter deviation from optimum for logistic regression')
    parser.add_argument('--logreg_strict_assumption', action="store_true", help='Use the assumption of logistic regression')
    parser.add_argument('--fedavgm_server_momentum', type=float, default=0.0, help='Momentum for FedAvgM')
    parser.add_argument('--fedavgm_server_lr', type=float, default=1.0, help='Learning rate for FedAvgM')
    parser.add_argument('--fedprox_mu', type=float, default=0.0, help='Mu for FedProx')
    parser.add_argument('--regmean_cov_interval', type=int, default=-1, help='Interval for computing the covs in regmean')
    parser.add_argument('--regmean_preconditioner_interval', type=int, default=-1,
                        help='Interval for computing the preconditioner in regmean')
    parser.add_argument('--regmean_update_steps_before_aggregate', type=int, default=-1,
                        help='Number of update steps immidiately before the aggregation for regmean')
    parser.add_argument('--regmean_ema_decay', type=float, default=-1.0, help='EMA decay for regmean')
    parser.add_argument('--regmean_reduce_nondiag', type=float, default=-1.0, help='Reduction multiplier on non-diag elements for regmean')
    parser.add_argument('--regmean_mixing_damping', type=float, default=0.0, help='Damping value for regmean')
    parser.add_argument('--regmean_precondition_damping', type=float, default=0.0, help='Damping value for regmean')
    parser.add_argument('--regmean_normalize_covs', action="store_true",
                        help='Whether to normalize the covs so that each cov has norm of 1 in regmean')
    parser.add_argument('--regmean_distribute_covs', action="store_true", help='Whether to distribute aggregated matrices of regmean')
    parser.add_argument('--regmean_reset_covs', action="store_true", help='Whether to reset covs each round in regmean')
    parser.add_argument('--regmean_compute_on_whole_data', action="store_true", help='Whether to compute covs on whole data in regmean')
    parser.add_argument('--regmean_cov_compute_frequency', type=int, default=1, help='Frequency of cov computation when using regmean_compute_on_whole_data (e.g., 2 means once every 2 rounds)')
    parser.add_argument('--regmean_cov_batch_size', type=int, default=-1, help='Batch size for computing covs')
    parser.add_argument('--regmean_precondition_local_grad', action="store_true", help='Whether to precondition local grads in regmean')
    parser.add_argument('--regmean_precondition_skip_first_round', action="store_true",
                        help='Whether to skip preconditioning in the first round of regmean')
    parser.add_argument('--kfac_mixing_damping', type=float, default=0.0, help='Damping value for kfac')
    parser.add_argument('--kfac_precondition_damping', type=float, default=0.0, help='Damping value for kfac')
    parser.add_argument('--kfac_use_cg_mixing', action="store_true", help='Whether to use CG for mixing in kfac')
    parser.add_argument('--kfac_cg_max_iter', type=int, default=0, help='Number of CG iterations for mixing in kfac')
    parser.add_argument('--kfac_distribute_covs', action="store_true", help='Whether to distribute aggregated matrices of kfac')
    parser.add_argument('--kfac_reset_covs', action="store_true", help='Whether to reset covs each round in kfac')
    parser.add_argument('--kfac_compute_on_whole_data', action="store_true", help='Whether to compute covs on whole data in kfac')
    parser.add_argument('--kfac_cov_batch_size', type=int, default=-1, help='Batch size for computing covs')
    parser.add_argument('--kfac_precondition_local_grad', action="store_true", help='Whether to precondition local grads in kfac')
    parser.add_argument('--kfac_mixing_ignore_bias', action="store_true", help='Whether to ignore bias in mixing in kfac')
    parser.add_argument('--kfac_fisher_type', type=str, choices=["fisher_mc", "fisher_emp", "fisher_exact"],
                        default="fisher_mc", help='Type of Fisher for kfac')
    parser.add_argument('--kfac_cov_interval', type=int, default=-1, help='Interval for computing the covs in kfac')
    parser.add_argument('--kfac_preconditioner_interval', type=int, default=-1,
                        help='Interval for computing the preconditioner in kfac')
    parser.add_argument('--kfac_ema_decay', type=float, default=-1.0, help='EMA decay for kfac')
    parser.add_argument('--kfac_use_asdl', action="store_true", help='Whether to use ASDL for kfac')
    parser.add_argument('--fedfish_cov_interval', type=int, default=-1, help='Interval for computing the covs in fedfish')
    parser.add_argument('--fedfish_preconditioner_interval', type=int, default=-1,
                        help='Interval for computing the preconditioner in fedfish')
    parser.add_argument('--fedfish_update_steps_before_aggregate', type=int, default=-1,
                        help='Number of update steps immidiately before the aggregation for fedfish')
    parser.add_argument('--fedfish_ema_decay', type=float, default=-1.0, help='EMA decay for fedfish')
    parser.add_argument('--fedfish_mixing_damping', type=float, default=0.0, help='Damping value for fedfish')
    parser.add_argument('--fedfish_precondition_damping', type=float, default=0.0, help='Damping value for fedfish')
    parser.add_argument('--fedfish_distribute_covs', action="store_true", help='Whether to distribute aggregated fishers of fedfish')
    parser.add_argument('--fedfish_reset_covs', action="store_true", help='Whether to reset fishers each round in fedfish')
    parser.add_argument('--fedfish_compute_on_whole_data', action="store_true", help='Whether to compute FIM on whole data in fedfish')
    parser.add_argument('--fedfish_fisher_type', type=str, default="exact",
                        choices=["exact", "mc", "emp", "batch_emp"], help='Type of Fisher for fedfish')
    parser.add_argument('--fedfish_fisher_shape', type=str, default="diag",
                        choices=["full", "layer_wise", "kron", "unit_wise", "diag"], help='Shape of Fisher for fedfish')
    parser.add_argument('--fedfish_precondition_local_grad', action="store_true", help='Whether to precondition local grads in fedfish')
    parser.add_argument('--fedfish_precondition_skip_first_round', action="store_true",
                        help='Whether to skip preconditioning in the first round of fedfish')
    parser.add_argument('--feddisco_base_algorithm', type=str, default="fedavg", choices=["fedavg"], help='Base algorithm for feddisco')
    parser.add_argument('--feddisco_discrepancy_metric', type=str, default="kl",
                        choices=["l1", "l2", "cosine", "kl"], help='Discrepancy metric for feddisco')
    parser.add_argument('--feddisco_a', type=float, default=0.5, help='a for feddisco')
    parser.add_argument('--feddisco_b', type=float, default=0.1, help='b for feddisco')
    parser.add_argument('--fedlaw_opt', type=str, default="adam", choices=["adam", "sgd"], help='Optimizer for FedLaw')
    parser.add_argument('--fedlaw_lr', type=float, default=0.01, help='Learning rate for FedLAW')
    parser.add_argument('--fedlaw_sgd_momentum', type=float, default=0.0, help='Momentum for SGD in FedLAW')
    parser.add_argument('--fedlaw_adam_beta1', type=float, default=0.5, help='beta1 for Adam in FedLAW')
    parser.add_argument('--fedlaw_adam_beta2', type=float, default=0.999, help='beta2 for Adam in FedLAW')
    parser.add_argument('--fedlaw_lr_sched', type=str, default="steplr", choices=["none", "steplr"], help='LR scheduler for FedLAW')
    parser.add_argument('--fedlaw_steplr_step_size', type=int, default=20, help='Step size for StepLR in FedLAW')
    parser.add_argument('--fedlaw_steplr_gamma', type=float, default=0.5, help='Gamma for StepLR in FedLAW')
    parser.add_argument('--fedlaw_epoch', type=int, default=100, help='Number of epochs for FedLAW')
    parser.add_argument('--fedsophia_beta1', type=float, default=0.965, help='Beta1 for FedSophia')
    parser.add_argument('--fedsophia_beta2', type=float, default=0.99, help='Beta2 for FedSophia')
    parser.add_argument('--fedsophia_eps', type=float, default=1e-15, help='Epsilon for FedSophia')
    parser.add_argument('--fedsophia_rho', type=float, default=0.04, help='Rho for FedSophia')
    parser.add_argument('--fedsophia_hess_interval', type=int, default=10, help='Hessian update interval for FedSophia')
    parser.add_argument('--fedsophia_hess_batch_size', type=int, default=-1, help='Num of data samples to compute Hessian for FedSophia')
    parser.add_argument('--ltda_rho', type=float, default=0.01, help='Regularization parameter (rho) for LTDA optimizer')
    parser.add_argument('--ltda_eps', type=float, default=1e-8, help='Epsilon for numerical stability in LTDA optimizer')
    parser.add_argument('--fedadam_server_lr', type=float, default=0.01, help='Server learning rate for FedAdam')
    parser.add_argument('--fedadam_beta1', type=float, default=0.9, help='Server momentum for FedAdam')
    parser.add_argument('--fedadam_beta2', type=float, default=0.99, help='Server momentum for FedAdam')
    parser.add_argument('--fedadam_tau', type=float, default=1e-3, help='Adaptive parameter for FedAdam')
    parser.add_argument('--fednew_rho', type=float, default=1.0, help='Rho for FedNew')
    parser.add_argument('--fednew_alpha', type=float, default=0.5, help='Alpha for FedNew')
    parser.add_argument('--fedns_sketch_size', type=int, default=20, help='Sketch size (m) for FedNS')
    parser.add_argument('--fedns_sketch_method', type=str, default="gaussian", 
                        choices=["gaussian", "rademacher"], help='Sketching method for FedNS')
    parser.add_argument('--mixing_override', type=str, default="none", choices=["none", "feddisco", "fedavg"], help='Override mixing')
    parser.add_argument('--batch_size', type=int, required=True, help='Batch size')
    parser.add_argument('--eval_batch_size', type=int, help='Batch size for evaluation')
    parser.add_argument('--eval_interval', type=int, default=1, help='Interval for evaluation')
    parser.add_argument('--max_seq_length', type=int, default=128, help='Maximum sequence length')
    parser.add_argument('--lr', type=float, required=True, help='Learning rate')
    parser.add_argument('--lr_scheduler', type=str, default="none", help='Learning rate scheduler')
    parser.add_argument('--max_grad_norm', type=float, default=-1.0, help='Maximum gradient norm')
    parser.add_argument('--warmup_steps', type=int, default=-1, help='Warmup steps')
    parser.add_argument('--warmup_ratio', type=float, default=0.0, help='Warmup ratio')
    parser.add_argument('--momentum', type=float, default=0.0, help='Momentum for SGD')
    parser.add_argument('--dampening', type=float, default=0.0, help='Dampening value for SGD optimizer')
    parser.add_argument('--weight_decay', type=float, default=0.0, help='Weight decay')
    parser.add_argument('--nesterov', type=bool, default=True, action=argparse.BooleanOptionalAction, help='Nesterov momentum')
    parser.add_argument('--adam_beta1', type=float, default=0.9, help='Adam beta1')
    parser.add_argument('--adam_beta2', type=float, default=0.999, help='Adam beta2')
    parser.add_argument('--adam_eps', type=float, default=1e-8, help='Adam epsilon')
    parser.add_argument('--adam_amsgrad', type=bool, default=False, action=argparse.BooleanOptionalAction, help='Adam amsgrad')
    parser.add_argument('--adam_aggregate_statistics', type=bool, default=True,
                        action=argparse.BooleanOptionalAction, help='Whether to aggregate Adam statistics')
    parser.add_argument('--use_proxy_data', action='store_true', help='Use proxy data')
    parser.add_argument('--num_proxy_data', type=int, default=-1, help='Number of proxy data')
    parser.add_argument('--proxy_data_imb_rho', type=float, default=1.0, help='Imbalance factor for proxy data')
    parser.add_argument('--proxy_batch_size', type=int, help='Imbalance factor for proxy data')
    parser.add_argument('--proxy_data_kind', type=str, default="test", choices=["test", "val"],
                        help='Which split to use for proxy data. Train data is not supported because \
                            it requires us to use Subset of Subset, which is unsupported with dirichlet distribution')
    parser.add_argument('--seed', type=int, help='Random seed')
    parser.add_argument('--enable_full_determinism', action='store_true', help='Make operations deterministic')
    parser.add_argument('--sequential', action='store_true', help='Sequential training and evaluation')
    parser.add_argument('--move_to_cpu', action='store_true', help='Move model to CPU')
    parser.add_argument('--use_server', action='store_true', help='Exclulsively use a GPU for the server')
    parser.add_argument('--disable_wandb', action='store_true', help='Disable Weights & Biases')

    args = parser.parse_args()
    assert (not (args.inner_loop <= 0 and args.inner_epoch <= 0)) or (not (args.inner_loop > 0 and args.inner_epoch > 0)), \
        "Either but not both of inner_loop or inner_epoch must be specified"
    assert not (args.warmup_steps > 0 and args.warmup_ratio > 0.0), "Both warmup_steps and warmup_ratio cannot be specified"
    args.dataset.sort()
    if torch.cuda.is_available():
        args.gpu_type = torch.cuda.get_device_name()
    args.gpu_count = torch.cuda.device_count()
    if len(args.dataset) == 1 and args.data_dist_strategy == "default" and not args.dataset == ["femnist"]:
        args.data_dist_strategy = "even"
    if args.num_participants is not None and args.participants_ratio is not None:
        raise ValueError("Either one of num_participants or participants_ratio must be specified")
    if args.num_participants is None and args.participants_ratio is None:
        args.num_participants = args.num_clients
        args.participants_ratio = 1.0
    elif args.num_participants is not None and args.participants_ratio is None:
        args.participants_ratio = args.num_participants / args.num_clients
    elif args.num_participants is None and args.participants_ratio is not None:
        assert 0.0 < args.participants_ratio <= 1.0, "participants_ratio must be in (0, 1]"
        args.num_participants = max(int(args.num_clients * args.participants_ratio), 1)
    if args.algorithm == "fedlaw":
        args.use_proxy_data = True
    if args.algorithm == "regmean":
        if not args.use_proxy_data:
            if args.regmean_ema_decay <= 0.0 and args.regmean_compute_on_whole_data:
                args.regmean_cov_interval = -1
                args.regmean_update_steps_before_aggregate = -1
            else:
                assert (args.regmean_cov_interval > 0) != (args.regmean_update_steps_before_aggregate > 0)
            # assert not (args.regmean_reset_covs and args.regmean_distribute_covs)
        else:
            assert args.regmean_ema_decay == -1.0 and args.regmean_cov_interval == -1 and args.regmean_update_steps_before_aggregate == -1
        if args.regmean_reduce_nondiag > 0.0:
            assert args.regmean_mixing_damping == 0.0
        assert args.regmean_mixing_damping >= 0.0 and args.regmean_precondition_damping >= 0.0
        assert not (args.regmean_compute_on_whole_data and args.use_proxy_data)
        if args.regmean_compute_on_whole_data:
            assert args.regmean_ema_decay == -1.0 and args.regmean_cov_interval == -1 and args.regmean_update_steps_before_aggregate == -1
        if args.regmean_cov_interval <= 0:
            args.regmean_preconditioner_interval = -1
        elif args.regmean_preconditioner_interval < args.regmean_cov_interval or args.regmean_ema_decay <= 0.0:
            args.regmean_preconditioner_interval = args.regmean_cov_interval
    if args.algorithm == "kfac":
        assert args.kfac_mixing_damping >= 0 and args.kfac_precondition_damping >= 0.0
        assert not (args.kfac_use_cg_mixing and args.kfac_distribute_covs), "CG mixing is not supported with distributed covs"
        assert not (args.kfac_use_cg_mixing and args.kfac_cg_max_iter <= 0), "Number of CG iterations must be specified"
        assert not (args.kfac_use_cg_mixing and args.kfac_mixing_damping > 0.0), "Damping is not supported with CG mixing"
        assert not (args.kfac_use_asdl and args.kfac_distribute_covs), "ASDL is not supported with distributing covs"
        if args.kfac_compute_on_whole_data:
            assert args.kfac_ema_decay <= 0.0 and args.kfac_cov_interval == -1 \
                and args.kfac_preconditioner_interval == -1 and args.kfac_reset_covs
        elif args.kfac_ema_decay <= 0.0:
            assert args.kfac_cov_interval > 0 and args.kfac_cov_interval == args.kfac_preconditioner_interval
        else:
            assert args.kfac_cov_interval > 0 and args.kfac_preconditioner_interval > 0 and not args.kfac_reset_covs
        if args.kfac_cov_interval > 0:
            assert args.kfac_cov_interval <= args.kfac_preconditioner_interval
        if not args.kfac_use_cg_mixing:
            assert args.kfac_cg_max_iter == 0
    if args.algorithm == "fedfish":
        if args.use_proxy_data:
            raise NotImplementedError("Proxy data is not supported for FedFish")
        if not (args.fedfish_ema_decay == -1.0 and args.fedfish_cov_interval == -1 and args.fedfish_update_steps_before_aggregate == -1
                and args.fedfish_reset_covs and args.fedfish_compute_on_whole_data
                and args.fedfish_fisher_type == "batch_emp" and args.fedfish_fisher_shape == "diag"):
            raise NotImplementedError("Only default settings are supported for FedFish")
        if args.fedfish_cov_interval <= 0:
            args.fedfish_preconditioner_interval = -1
        else:
            args.fedfish_preconditioner_interval = max(args.fedfish_cov_interval, args.fedfish_preconditioner_interval)
    if args.eval_batch_size is None:
        args.eval_batch_size = args.batch_size
    if args.proxy_batch_size is None:
        args.proxy_batch_size = args.batch_size
    if args.train_data_imb_rho != 1.0:
        assert len(args.dataset) == 1, "Imbalance factor in train dataset is only supported for a single dataset"
    if args.use_proxy_data:
        assert len(args.dataset) == 1, "Proxy data is only supported for a single dataset"
        assert args.num_proxy_data > 0, "Number of proxy data must be specified"
    if args.nesterov and (args.momentum <= 0.0 or args.dampening != 0.0):
        args.nesterov = False
    if args.model not in ["roberta-base"]:
        if args.pretrained:
            print(f"Pretrained model is not supported for the specified model: {args.model}")
            args.pretrained = False
    if args.algorithm == "fedsophia":
        if args.client_opt != "sophia":
            print(f"Client optimizer is not sophia for FedSophia, changing to sophia")
            args.client_opt = "sophia"
        if args.fedsophia_hess_batch_size <= 0:
            args.fedsophia_hess_batch_size = args.batch_size
        assert args.fedsophia_hess_interval > 0, "Hessian update interval must be specified for FedSophia"
    if args.algorithm == "ltda":
        if args.client_opt != "ltda":
            print(f"Client optimizer is not LTDA for LTDA, changing to ltda")
            args.client_opt = "ltda"
        assert args.ltda_rho > 0.0, "Regularization parameter (rho) must be specified for LTDA"
        assert args.ltda_eps > 0.0, "Epsilon must be specified for LTDA"
    if args.model == "logreg_fednl":
        assert args.algorithm not in ["regmean", "kfac"] and not (args.algorithm == "fedfish" and args.fedfish_precondition_local_grad)
        if args.algorithm == "fedprox":
            assert args.logreg_lmb == args.fedprox_mu, "Regularization parameter must be equal to mu for FedProx"
    if args.seed is None:
        args.seed = int(time.time())
    if args.algorithm in ["newton", "fednl", "fedns"]:
        assert args.model == "logreg_fednl", "Newton-based methods are only supported for logistic regression"
    if args.dataset == ["femnist"]:
        assert args.data_dist_strategy == "default", "FEMNIST dataset is only supported with default data distribution strategy"
        assert args.train_data_imb_rho == 1.0, "FEMNIST dataset is only supported with balanced data distribution"
        assert args.num_clients == 3597, "FEMNIST dataset is only supported with 3597 clients"
        assert args.dirichlet_alpha == -1, "FEMNIST dataset is only supported with builtin non-iid data distribution"
    # if args.use_server:
    #     assert args.gpu_count == args.num_participants + 1, "Number of GPUs must be equal to the number of clients + 1" 
    return args

def main():
    args = parse_args()

    # Set random seeds
    set_random_seeds(args.seed, args.enable_full_determinism)

    # Create data manager
    dm = get_dm_class(args.dataset[0])(args)

    # Create clients
    clients = [Client(id=i, dm=dm, config=args) for i in range(args.num_clients)]
    for client in clients:
        attr_name = f"client{client.id+1}_num_data" if len(args.dataset) == 1 else f"{client.dataset_name}_num_data"
        setattr(args, attr_name, client.num_data)

    # Create the server
    server = Server(clients, dm, args)

    # Initialize Weights & Biases
    project = os.getenv("WANDB_PROJECT", None)
    entity = os.getenv("WANDB_ENTITY", None)
    wandb.init(project=project, entity=entity, config=args,
               mode="disabled" if args.disable_wandb else None) #, settings=wandb.Settings(start_method="fork"))

    if len(args.dataset) == 1:
        server.log_data_dist()

    # Start the timer
    start = time.perf_counter()
    elapsed_time = 0

    # Evaluate the initial model
    best_eval_key_scores = {}
    metrics = server.evaluate()
    metrics["elapsed_time"] = 0.0
    metrics["communication_round"] = 0
    metrics["num_examples_seen"] = 0
    s = "[0]"
    prefix = None
    if "val_key_score_avg" in metrics:
        prefix = "val"
    elif "test_key_score_avg" in metrics:
        prefix = "test"
    if prefix:
        s += f" {prefix}_key_score_avg: {metrics[f'{prefix}_key_score_avg']:.4f}, {prefix}_loss_avg: {metrics[f'{prefix}_loss_avg']:.4f}"
        best_eval_key_scores[f"{prefix}_key_score_avg"] = metrics[f"{prefix}_key_score_avg"]
        for dataset in args.dataset:
            best_eval_key_scores[f"{dataset}/{prefix}_key_score"] = metrics[f"{dataset}/{prefix}_key_score"]
    s += f", time: {time.perf_counter() - start:.2f}s, {metrics=}"
    print(s)
    wandb.log(metrics)
    start = time.perf_counter()
    # Start the training process
    for communication_round in range(args.communication_rounds):
        participants = select_participants(len(clients), args.num_participants)
        server.train_round(participants, round_number=communication_round)
        server.aggregate(participants)
        
        # Log the metrics after each evaluation interval
        if (communication_round + 1) % args.eval_interval == 0 or communication_round + 1 == args.communication_rounds:
            last_evaluated = communication_round + 1
            elapsed_time += time.perf_counter() - start
            metrics = server.evaluate()
            metrics["elapsed_time"] = elapsed_time
            metrics["communication_round"] = communication_round + 1
            metrics["num_examples_seen"] = sum([client.num_examples_seen for client in clients])
            s = f"[{communication_round+1}] local_train_loss_avg: {metrics['local_train_loss_avg']:.4f}"
            # s += f", global_train_loss_avg: {metrics['global_train_loss_avg']:.4f}"
            if prefix:
                s += f", {prefix}_loss_avg: {metrics[f'{prefix}_loss_avg']:.4f}"
                if metrics[f"{prefix}_key_score_avg"] > best_eval_key_scores[f'{prefix}_key_score_avg']:
                    best_eval_key_scores[f'{prefix}_key_score_avg'] = metrics[f"{prefix}_key_score_avg"]
                    for dataset in args.dataset:
                        best_eval_key_scores[f"{dataset}/{prefix}_key_score"] = metrics[f"{dataset}/{prefix}_key_score"]
            s += f", time: {time.perf_counter()-start:.2f}s, {metrics=}"
            print(s)
            wandb.log(metrics)
            start = time.perf_counter()

        if communication_round + 1 < args.communication_rounds:
            server.distribute_model()

    if last_evaluated != args.communication_rounds:
        elapsed_time += time.perf_counter() - start
        metrics = server.evaluate()
        metrics["elapsed_time"] = elapsed_time
        metrics["communication_round"] = communication_round + 1
        s = f"[{communication_round+1}]"
        if "test_key_score_avg" in metrics:
            s += f" test_key_score_avg: {metrics['test_key_score_avg']:.4f}, test_loss_avg: {metrics['test_loss_avg']:.4f}"
        s += f" time: {time.perf_counter()-start:.2f}s, {metrics=}"
        print(s)
        wandb.log(metrics)
    if prefix:
        wandb.run.summary[f"best_{prefix}_key_score_avg"] = best_eval_key_scores[f'{prefix}_key_score_avg']
        wandb.run.summary["best_eval_key_score_avg"] = best_eval_key_scores[f'{prefix}_key_score_avg']
        for dataset in args.dataset:
            wandb.run.summary[f"{dataset}/best_{prefix}_key_score"] = best_eval_key_scores[f"{dataset}/{prefix}_key_score"]
            wandb.run.summary[f"{dataset}/best_eval_key_score"] = best_eval_key_scores[f"{dataset}/{prefix}_key_score"]
    wandb.finish()

if __name__ == '__main__':
    main()
