from concurrent.futures import ProcessPoolExecutor, as_completed, wait
import copy
import math
import sys
from matplotlib import pyplot as plt
import numpy as np
from scipy import special
import torch
import torch.optim as optim
import torch.multiprocessing as mp
import wandb

from model import LogisticRegression_FedNL, create_model
from utils import get_data_loader, get_module_by_name, im2col_2d, reduce_non_diag, prepare_inputs, get_size

class Server:
    def __init__(self, clients, dm, config):
        self.clients = clients
        self.config = config
        self.dm = dm
        self.val_datasets, self.test_datasets = self.dm.val_dataset, self.dm.test_dataset
        self.val_data_loaders = []
        self.test_data_loaders = []
        for val_dataset in self.val_datasets:
            if val_dataset is not None and (not hasattr(val_dataset, 'features') or
                                              ({"label", "labels", "labels_ids"} & set(val_dataset.features))):
                self.val_data_loaders.append(get_data_loader(val_dataset, self.config.eval_batch_size, self.config.seed,
                                                             self.dm.collate_fn, shuffle=False, drop_last=False,
                                                             sequential=self.config.sequential))
            else:
                self.val_data_loaders.append(None)
        for test_dataset in self.test_datasets:
            if test_dataset is not None and (not hasattr(test_dataset, 'features') or
                                             ({"label", "labels", "labels_ids"} & set(test_dataset.features))):
                self.test_data_loaders.append(get_data_loader(test_dataset, self.config.eval_batch_size, self.config.seed,
                                                              self.dm.collate_fn, shuffle=False, drop_last=False,
                                                              sequential=self.config.sequential))
            else:
                self.test_data_loaders.append(None)
        if self.config.dataset != ["femnist"]:
            self.whole_train_data_loader = get_data_loader(self.dm.whole_train_dataset[0], self.config.eval_batch_size,
                                                        self.config.seed, self.dm.collate_fn, shuffle=False,
                                                        drop_last=False, sequential=self.config.sequential)
        self.num_gpus = torch.cuda.device_count()
        if self.num_gpus == 0:
            self.num_gpus = None
        self.aggregated_model = None
        if self.config.algorithm == "fedavgm":
            self.moment_v = copy.deepcopy(self.clients[0].model.state_dict())
            for key in self.moment_v.keys():
                self.moment_v[key] = 0
        elif self.config.algorithm == "scaffold":
            self.c_global = copy.deepcopy(self.clients[0].model.state_dict())
            for key in self.c_global.keys():
                self.c_global[key] = 0
        elif self.config.algorithm == "fedadam":
            self.moment_v = copy.deepcopy(self.clients[0].model.state_dict())
            self.moment_v_sq = copy.deepcopy(self.clients[0].model.state_dict())
            for key in self.moment_v.keys():
                self.moment_v[key] = 0
                self.moment_v_sq[key].data.fill_(self.config.fedadam_tau ** 2)
                self.moment_v_sq[key] = self.moment_v_sq[key].to(torch.device('cuda:0'))
        state_dicts = [client.model.state_dict() for client in self.clients]
        self.mismatched_keys = []
        for key in state_dicts[0].keys():
            if not (all([key in state_dict for state_dict in state_dicts[1:]]) and
                    all([state_dicts[0][key].shape == state_dict[key].shape for state_dict in state_dicts[1:]])):
                self.mismatched_keys.append(key)
        # Align the models of the clients with the model of the first client
        for client in self.clients[1:]:
            for n, p in client.model.named_parameters():
                if not n in self.mismatched_keys:
                    p.data.copy_(state_dicts[0][n].data)
        
        if config.use_proxy_data:
            assert len(config.dataset) == 1
            self.proxy_data_loader = get_data_loader(self.dm.proxy_dataset, config.proxy_batch_size,
                                                     config.seed, self.clients[0].dm.collate_fn, shuffle=True,
                                                     sequential=self.config.sequential)
            self.covs = {client.id: {} for client in self.clients}
            self.xn = {client.id: {} for client in self.clients}
        
        self.class_list = None
        if config.algorithm == "feddisco" or config.mixing_override == "feddisco":
            self.class_list = self.get_class_list()
            local_data_num = np.array(list(self.class_list.values()))
            local_dist = local_data_num / np.sum(local_data_num, axis=1)[:, None]
            global_class_dist = np.sum(local_data_num, axis=0)
            global_dist = global_class_dist / np.sum(global_class_dist)
            dist_diff = self.get_distribution_difference(local_dist, global_dist, config.feddisco_discrepancy_metric)
            weights = [client.num_data for client in self.clients]
            weights = np.array([w / sum(weights) for w in weights])
            self.feddisco_weights = weights - config.feddisco_a * dist_diff + config.feddisco_b
            self.feddisco_weights[self.feddisco_weights < 0.0] = 0.0
            self.feddisco_weights = self.feddisco_weights / np.sum(self.feddisco_weights)
            self.feddisco_weights = self.feddisco_weights.tolist()
        
        if not self.config.sequential and self.num_gpus is not None:
            mp.set_start_method('spawn')

    def log_data_dist(self):
        assert len(self.config.dataset) == 1
        num_class = self.clients[0].dm.num_labels[self.config.dataset[0]]
        self.class_list = self.get_class_list() if self.class_list is None else self.class_list
        clients = list(self.class_list.keys())
        data = np.array(list(self.class_list.values()))
        data_cum = data.cumsum(axis=1)
        # category_colors = plt.colormaps["RdYlGn"](np.linspace(0.15, 0.85, data.shape[1]))
        ax = plt.gca()
        ax.invert_yaxis()
        ax.set_xlim(0, np.sum(data, axis=1).max())
        ax.set_xlabel("Number of train data")
        for j, colname in enumerate([f"Class {i}" for i in range(num_class)]):
            widths = data[:, j]
            starts = data_cum[:, j] - widths
            ax.barh(clients, widths, left=starts, height=0.5, label=colname)
        wandb.log({"Data Distribution": plt})
    
    def get_class_list(self):
        assert len(self.config.dataset) == 1
        num_class = self.clients[0].dm.num_labels[self.config.dataset[0]]
        class_list = {f"Client{i+1}": [0] * num_class for i in range(len(self.clients))}
        for i, client in enumerate(self.clients):
            class_dist = client.dm.get_class_dist(client.id)
            if self.config.algorithm == "feddisco":
                client.communication_cost += get_size(class_dist)
            for label, count in class_dist.items():
                class_list[f"Client{i+1}"][label] = count
        return class_list
    
    def get_distribution_difference(self, local_distributions, hypo_distribution, metric):
        if metric=='cosine':
            similarity_scores = local_distributions.dot(hypo_distribution)/ (np.linalg.norm(local_distributions, axis=1) *
                                                                             np.linalg.norm(hypo_distribution))
            difference = 1.0 - similarity_scores
        elif metric=='l1':
            difference = np.linalg.norm(local_distributions-hypo_distribution, ord=1, axis=1)
        elif metric=='l2':
            difference = np.linalg.norm(local_distributions-hypo_distribution, axis=1)
        elif metric=='kl':
            difference = special.kl_div(local_distributions, hypo_distribution)
            difference = np.sum(difference, axis=1)

            difference = np.array([0 for _ in range(len(difference))]) if np.sum(difference) == 0 else difference / np.sum(difference)
        return difference

    def select_participants(self, num_participants):
        # Randomly select 'num_participants' nodes to participate in the training round
        return sorted(torch.randperm(len(self.clients))[:num_participants].tolist())

    def train_client(self, client, gpu_index, round_number=None):
        device = torch.device(f'cuda:{gpu_index}') if torch.cuda.is_available() else torch.device('cpu')
        client.model.to(device)
        if self.config.algorithm == "regmean":
            for key, cov in client.covs.items():
                if key != "meta_info":
                    client.covs[key] = cov.to(device)
        elif self.config.algorithm == "kfac":
            for key, cov in client.covs.items():
                if key != "meta_info":
                    client.covs[key]['A'] = cov['A'].to(device)
                    client.covs[key]['B'] = cov['B'].to(device)
        client.train(c_global=self.c_global if self.config.algorithm == "scaffold" else None, round_number=round_number)
        if self.config.move_to_cpu and self.num_gpus > 0 and (self.config.num_clients > self.config.num_participants or
                                                              self.config.num_participants > self.num_gpus):
            client.model.to(torch.device('cpu'))
            if self.config.algorithm == "regmean":
                for key, cov in client.covs.items():
                    if key != "meta_info":
                        client.covs[key] = cov.to(torch.device('cpu'))
            elif self.config.algorithm == "kfac":
                for key, cov in client.covs.items():
                    if key != "meta_info":
                        client.covs[key]['A'] = cov['A'].to(torch.device('cpu'))
                        client.covs[key]['B'] = cov['B'].to(torch.device('cpu'))

    def train_round(self, participants_indices, round_number=None):
        if not self.config.sequential:
            # Use a ThreadPool to simulate GPU parallelism
            with ProcessPoolExecutor(max_workers=self.num_gpus) as executor:
                futures = []
                for i, idx in enumerate(participants_indices):
                    futures.append(executor.submit(self.train_client, self.clients[idx],
                                                   i % self.num_gpus if self.num_gpus is not None else None,
                                                   round_number))
                wait(futures)
                for future in futures:
                    future.result()
        else:
            for i, idx in enumerate(participants_indices):
                self.train_client(self.clients[idx], i % self.num_gpus if self.num_gpus is not None else None, round_number)
        if self.config.algorithm == "scaffold":
            total_delta = copy.deepcopy(self.c_global)
            for key in total_delta.keys():
                total_delta[key] = 0
                for idx in participants_indices:
                    total_delta[key] += self.clients[idx].c_delta[key] / self.config.num_clients
                self.c_global[key] += total_delta[key]

    def aggregate(self, participants_indices):
        # Compute the weights of the participants
        if self.config.algorithm == "feddisco" or self.config.mixing_override == "feddisco":
            weights = [self.feddisco_weights[idx] for idx in participants_indices]
            weights = [w / sum(weights) for w in weights]
        elif self.config.weighted_aggregation or self.config.algorithm == "fedlaw":
            weights = [self.clients[idx].num_data for idx in participants_indices]
            weights = [w / sum(weights) for w in weights]
        else:
            weights = [1 / len(participants_indices)] * len(participants_indices)
        if self.config.algorithm == "fedavgm":
            old_w = copy.deepcopy(self.aggregated_model)
            delta_w = copy.deepcopy(self.aggregated_model)
        # Aggregate the models of the participants
        if self.config.algorithm in ["fedavg", "fedavgm", "fedprox", "scaffold", "fedsophia", "ltda"] \
            or self.config.mixing_override in ["fedavg", "feddisco"] \
            or (self.config.algorithm == "feddisco" and self.config.feddisco_base_algorithm == "fedavg"):
            self.aggregated_model = self.simple_average(participants_indices, weights)
        elif self.config.algorithm == "regmean":
            self.aggregated_model = self.regmean(participants_indices, weights)
        elif self.config.algorithm == "kfac":
            self.aggregated_model = self.kfac(participants_indices, weights)
        elif self.config.algorithm == "newton":
            self.aggregated_model = self.newton(participants_indices, weights)
        elif self.config.algorithm == "fednl":
            self.aggregated_model = self.fednl(participants_indices, weights)
        elif self.config.algorithm == "fedns":
            self.aggregated_model = self.fedns(participants_indices, weights)
        elif self.config.algorithm == "fednew":
            self.aggregated_model = self.fednew(participants_indices, weights)
        elif self.config.algorithm == "fedlaw":
            self.aggregated_model = self.fedlaw(participants_indices, weights)
        elif self.config.algorithm == "fedfish":
            self.aggregated_model = self.fedfish(participants_indices, weights)
        elif self.config.algorithm == "fedadam":
            self.aggregated_model = self.fedadam(participants_indices, weights)
        else:
            raise ValueError(f"Unsupported aggregation algorithm: {self.config.algorithm}")
        
        if self.config.algorithm == "fedavgm":
            for key in delta_w.keys():
                delta_w[key] = old_w[key] - self.aggregated_model[key]
                self.moment_v[key] = self.config.fedavgm_server_momentum * self.moment_v[key] + delta_w[key]
                update_direction = delta_w[key] + self.config.fedavgm_server_momentum * self.moment_v[key]
                self.aggregated_model[key] = old_w[key] - self.config.fedavgm_server_lr * update_direction

        if self.config.adam_aggregate_statistics and "adam" in self.config.client_opt:
            self.aggregated_exp_avgs, self.aggregated_exp_avgs_sq = self.aggregate_adam_statistics(participants_indices, weights)

    def distribute_model(self):
        for client in self.clients:
            client.update_model(self.aggregated_model)
            if self.config.adam_aggregate_statistics and "adam" in self.config.client_opt:
                client.update_adam_statistics(self.aggregated_exp_avgs, self.aggregated_exp_avgs_sq)

    def simple_average(self, participants_indices, weights):
        device = torch.device(f'cuda:0') if torch.cuda.is_available() else torch.device('cpu')
        aggregated_model = {}
        state_dicts = [self.clients[idx].model.state_dict() for idx in participants_indices]
        for key in state_dicts[0].keys():
            if not key in self.mismatched_keys:
                aggregated_model[key] = sum([state_dict[key].mul(weights[i]).to(device) for i, state_dict in enumerate(state_dicts)])
        return aggregated_model
    
    def fedadam(self, participants_indices, weights):
        device = torch.device(f'cuda:0') if torch.cuda.is_available() else torch.device('cpu')
        aggregated_model = {}
        state_dicts = [self.clients[idx].model.state_dict() for idx in participants_indices]
        old_w = copy.deepcopy(self.aggregated_model)
        delta_w = {}
        for key in state_dicts[0].keys():
            if not key in self.mismatched_keys:
                for i, state_dict in enumerate(state_dicts):
                    if not key in delta_w:
                        delta_w[key] = (state_dict[key].to(device) - old_w[key]) * weights[i]
                    else:
                        delta_w[key] += (state_dict[key].to(device) - old_w[key]) * weights[i]
                self.moment_v[key] = self.config.fedadam_beta1 * self.moment_v[key] + (1 - self.config.fedadam_beta1) * delta_w[key]
                self.moment_v_sq[key] = self.config.fedadam_beta2 * self.moment_v_sq[key] + (1 - self.config.fedadam_beta2) * delta_w[key].pow(2)
                aggregated_model[key] = old_w[key] + self.config.fedadam_server_lr * self.moment_v[key] / (self.moment_v_sq[key].sqrt() + self.config.fedadam_tau)
        return aggregated_model
    
    # Perform preconditioned mixing for FedPM using FOOF matrices
    def regmean(self, participants_indices, weights):
        device = torch.device(f'cuda:0') if torch.cuda.is_available() else torch.device('cpu')
        aggregated_model = {}
        state_dicts = [self.clients[idx].model.state_dict() for idx in participants_indices]
        if self.config.use_proxy_data:
            all_covs = self.get_proxy_covs(participants_indices)
        else:
            all_covs = [self.clients[idx].covs for idx in participants_indices]
        for key in state_dicts[0].keys():
            h_avged = False
            valid = not key in self.mismatched_keys
            if valid and key.endswith(".weight"):
                module_name = key[:-len(".weight")]
                if module_name in all_covs[0]:
                    cov_m_ws, covs = [], []
                    if self.config.regmean_distribute_covs:
                        covs2dist = []
                    is_conv_2d = "meta_info" in all_covs[0] and "conv_2d" in all_covs[0]["meta_info"] and \
                        module_name in all_covs[0]["meta_info"]["conv_2d"]
                    if is_conv_2d:
                        original_shape = state_dicts[0][key].size()
                    for i, cov in enumerate(all_covs):
                        param_cov = cov[module_name].mul(weights[i]).to(device)
                        if self.config.regmean_distribute_covs:
                            covs2dist.append(param_cov)
                        if self.config.regmean_normalize_covs:
                            param_cov = param_cov / torch.linalg.matrix_norm(param_cov)
                        if self.config.regmean_reduce_nondiag >= 0.0:
                            param_cov = reduce_non_diag(param_cov, a=self.config.regmean_reduce_nondiag)
                        elif self.config.regmean_mixing_damping > 0.0:
                            param_cov = param_cov.add(
                                torch.diag_embed(torch.full((param_cov.size(0),), self.config.regmean_mixing_damping)).to(device))
                        param = state_dicts[i][key].to(device)
                        if is_conv_2d:
                            param = param.view(param.size(0), -1)
                            cov_m_ws.append(torch.matmul(param, param_cov))
                        else:
                            cov_m_ws.append(torch.matmul(param_cov, param.transpose(0, 1)))
                        covs.append(param_cov)
                    sum_cov = sum(covs)
                    sum_cov_m_ws = sum(cov_m_ws)
                    if self.config.regmean_distribute_covs:
                        sum_cov2dist = sum(covs2dist)
                        for client in self.clients:
                            client.covs[module_name] = sum_cov2dist
                    try:
                        u = torch.linalg.cholesky(sum_cov)
                        sum_cov_inv = torch.cholesky_inverse(u)
                    except:
                        try:
                            sum_cov_inv = torch.inverse(sum_cov)
                        except Exception as e:
                            sys.exit(f"Error inverting covariance matrix: {e}")
                    if is_conv_2d:
                        aggregated_model[key] = torch.matmul(sum_cov_m_ws, sum_cov_inv).view(original_shape)
                    else:
                        aggregated_model[key] = torch.matmul(sum_cov_inv, sum_cov_m_ws).transpose(0, 1)
                    h_avged = True
            if not h_avged and valid:
                aggregated_model[key] = sum([state_dict[key].mul(weights[i]).to(device) for i, state_dict in enumerate(state_dicts)])
        return aggregated_model
    
    def kfac(self, participants_indices, weights):
        device = torch.device(f'cuda:0') if torch.cuda.is_available() else torch.device('cpu')
        aggregated_model = {}
        state_dicts = [self.clients[idx].model.state_dict() for idx in participants_indices]
        all_covs = [self.clients[idx].covs for idx in participants_indices]
        for key in state_dicts[0].keys():
            h_avged = False
            valid = not key in self.mismatched_keys
            if valid and key.endswith(".weight"):
                module_name = key[:-len(".weight")]
                bias_key = key.replace(".weight", ".bias")
                ignore_bias = self.config.kfac_mixing_ignore_bias or not bias_key in state_dicts[0] or bias_key in self.mismatched_keys
                if module_name in all_covs[0]:
                    cov_m_ws, cov_m_ws_bias, covs_A, covs_B, params, params_bias = [], [], [], [], [], []
                    for i, cov in enumerate(all_covs):
                        param_cov_A = cov[module_name]['A'].mul(weights[i]).to(device)
                        param_cov_B = cov[module_name]['B'].mul(weights[i]).to(device)
                        param = state_dicts[i][key].to(device)
                        param = param.view(param_cov_B.size(0), -1)
                        cov_m_ws.append(param_cov_B.mm(param).mm(param_cov_A))
                        if not ignore_bias:
                            param_bias = state_dicts[i][bias_key].to(device)
                            cov_m_ws_bias.append(param_cov_B.mv(param_bias))
                        if self.config.kfac_use_cg_mixing:
                            params.append(param.mul(weights[i]))
                            if not ignore_bias:
                                params_bias.append(param_bias.mul(weights[i]))
                        covs_A.append(param_cov_A)
                        covs_B.append(param_cov_B)
                    sum_cov_m_ws = sum(cov_m_ws)
                    if not ignore_bias:
                        sum_cov_m_ws_bias = sum(cov_m_ws_bias)
                    if not self.config.kfac_use_cg_mixing:
                        sum_cov_A = sum(covs_A)
                        sum_cov_B = sum(covs_B)
                        if self.config.kfac_distribute_covs:
                            for client in self.clients:
                                client.covs[module_name]['A'] = sum_cov_A
                                client.covs[module_name]['B'] = sum_cov_B
                        damping_A = damping_B = self.config.kfac_mixing_damping
                        if self.config.kfac_mixing_damping > 0.0:
                            A_eig_mean = sum_cov_A.trace() / sum_cov_A.size(0)
                            B_eig_mean = sum_cov_B.trace() / sum_cov_B.size(0)
                            pi = torch.square(A_eig_mean / B_eig_mean)
                            if pi != 0 and pi != float('inf'):
                                r = self.config.kfac_mixing_damping ** 0.5
                                damping_A = r * pi
                                damping_B = r / pi
                        diag = torch.diagonal(sum_cov_A)
                        diag += damping_A
                        try:
                            u = torch.linalg.cholesky(sum_cov_A)
                            sum_cov_inv_A = torch.cholesky_inverse(u)
                        except:
                            try:
                                sum_cov_inv_A = torch.inverse(sum_cov_A)
                            except Exception as e:
                                sys.exit(f"Error inverting covariance matrix A: {e}")
                        diag -= damping_A
                        diag = torch.diagonal(sum_cov_B)
                        diag += damping_B
                        try:
                            u = torch.linalg.cholesky(sum_cov_B)
                            sum_cov_inv_B = torch.cholesky_inverse(u)
                        except:
                            try:
                                sum_cov_inv_B = torch.inverse(sum_cov_B)
                            except Exception as e:
                                sys.exit(f"Error inverting covariance matrix B: {e}")
                        diag -= damping_B
                        aggregated_model[key] = sum_cov_inv_B.mm(sum_cov_m_ws).mm(sum_cov_inv_A).view_as(state_dicts[0][key])
                        if not ignore_bias:
                            aggregated_model[bias_key] = sum_cov_inv_B.mv(sum_cov_m_ws_bias).view_as(state_dicts[0][bias_key])
                    else:
                        def mvp_fn(vec):
                            reshaped_vec = vec.reshape(sum_cov_m_ws.shape)
                            matvec = None
                            for cov_A, cov_B in zip(covs_A, covs_B):
                                if matvec is None:
                                    matvec = torch.matmul(torch.matmul(cov_B, reshaped_vec), cov_A)
                                else:
                                    matvec += torch.matmul(torch.matmul(cov_B, reshaped_vec), cov_A)
                            return matvec.flatten()
                        x = sum(params).flatten()
                        b = sum_cov_m_ws.flatten()
                        bnrm2 = torch.linalg.norm(b)
                        atol = 1e-5 * bnrm2
                        if bnrm2 == 0:
                            aggregated_model[key] = b.view_as(state_dicts[0][key])
                        Ax = mvp_fn(x)
                        r = b.add(Ax, alpha=-1)
                        p = r.clone()
                        rho_prev = r.dot(r)
                        for i in range(self.config.kfac_cg_max_iter):
                            Ap = mvp_fn(p)
                            alpha = rho_prev / p.dot(Ap)
                            x += alpha * p
                            r -= alpha * Ap
                            rr = r.dot(r)
                            if torch.sqrt(rr) < atol:
                                aggregated_model[key] = x.view_as(state_dicts[0][key])
                                break
                            beta = rr / rho_prev
                            p = r + beta * p
                            rho_prev = rr
                        aggregated_model[key] = x.view_as(state_dicts[0][key])
                        if not ignore_bias:
                            def mvp_fn_bias(vec):
                                reshaped_vec = vec.reshape(sum_cov_m_ws_bias.shape)
                                matvec = None
                                for cov_B in covs_B:
                                    if matvec is None:
                                        matvec = torch.matmul(cov_B, reshaped_vec)
                                    else:
                                        matvec += torch.matmul(cov_B, reshaped_vec)
                                return matvec.flatten()
                            x = sum(params_bias).flatten()
                            b = sum_cov_m_ws_bias.flatten()
                            bnrm2 = torch.linalg.norm(b)
                            atol = 1e-5 * bnrm2
                            if bnrm2 == 0:
                                aggregated_model[bias_key] = b.view_as(state_dicts[0][bias_key])
                            Ax = mvp_fn_bias(x)
                            r = b.add(Ax, alpha=-1)
                            p = r.clone()
                            rho_prev = r.dot(r)
                            for i in range(self.config.kfac_cg_max_iter):
                                Ap = mvp_fn_bias(p)
                                alpha = rho_prev / p.dot(Ap)
                                x += alpha * p
                                r -= alpha * Ap
                                rr = r.dot(r)
                                if torch.sqrt(rr) < atol:
                                    aggregated_model[bias_key] = x.view_as(state_dicts[0][bias_key])
                                    break
                                beta = rr / rho_prev
                                p = r + beta * p
                                rho_prev = rr
                            aggregated_model[bias_key] = x.view_as(state_dicts[0][bias_key])
                    h_avged = True
            elif valid and key.endswith(".bias") and key.replace(".bias", ".weight") in state_dicts[0] \
                and not self.config.kfac_mixing_ignore_bias:
                h_avged = True
            if not h_avged and valid:
                aggregated_model[key] = sum([state_dict[key].mul(weights[i]).to(device) for i, state_dict in enumerate(state_dicts)])
        return aggregated_model
    
    # Perform preconditioned mixing for FedPM using Hessian
    def newton(self, participants_indices, weights):
        assert self.config.model == "logreg_fednl", "Newton's method is only supported for logistic regression"
        device = torch.device(f'cuda:0') if torch.cuda.is_available() else torch.device('cpu')
        aggregated_model = {}
        params = [self.clients[idx].model.x.to(device) for idx in participants_indices]
        all_hessians = [self.clients[idx].hessian.to(device) for idx in participants_indices]
        aggregated_hessian = sum([hessian.mul(weights[i]) for i, hessian in enumerate(all_hessians)])
        hwp = sum([torch.matmul(hessian, param).mul(weights[i])
                    for i, (hessian, param) in enumerate(zip(all_hessians, params))])
        for key in self.clients[0].model.state_dict().keys():
            aggregated_model[key] = torch.linalg.solve(aggregated_hessian, hwp)
        assert len(self.clients[0].model.state_dict().keys()) == 1, "Only one parameter is supported for Newton's method"
        return aggregated_model
    
    def fednl(self, participants_indices, weights):
        assert self.config.model == "logreg_fednl", "FedNL is only supported for logistic regression"
        device = torch.device(f'cuda:0') if torch.cuda.is_available() else torch.device('cpu')
        aggregated_model = {}
        grads = [self.clients[idx].model.x.grad.to(device) for idx in participants_indices]
        all_hessians = [self.clients[idx].hessian.to(device) for idx in participants_indices]
        aggregated_grads = sum([grad.mul(weights[i]) for i, grad in enumerate(grads)])
        aggregated_hessian = sum([hessian.mul(weights[i]) for i, hessian in enumerate(all_hessians)])
        for key in self.clients[0].model.state_dict().keys():
            aggregated_model[key] = self.aggregated_model[key] - torch.linalg.solve(aggregated_hessian, aggregated_grads)
        assert len(self.clients[0].model.state_dict().keys()) == 1, "Only one parameter is supported for FedNL"
        return aggregated_model
    
    def fedns(self, participants_indices, weights):
        assert self.config.model == "logreg_fednl", "FedNS is only supported for logistic regression"
        device = torch.device(f'cuda:0') if torch.cuda.is_available() else torch.device('cpu')
        aggregated_model = {}
        grads = [self.clients[idx].model.x.grad.to(device) for idx in participants_indices]
        sketched_hessians = [self.clients[idx].sketched_hessian.to(device) for idx in participants_indices]
        
        # Aggregate gradients with weights
        aggregated_grads = sum([grad.mul(weights[i]) for i, grad in enumerate(grads)])
        
        # Stack sketched Hessians and apply sqrt of weights
        # weighted_sketched_hessians = [sh.mul(math.sqrt(weights[i])) for i, sh in enumerate(sketched_hessians)]
        # stacked_sketched_hessian = torch.cat(weighted_sketched_hessians, dim=0)
        
        # Reconstruct weighted Hessian from sketched version: H = S^T S
        # aggregated_hessian = stacked_sketched_hessian.T @ stacked_sketched_hessian

        aggregated_hessian = sum([weights[i] * (sh.T @ sh) for i, sh in enumerate(sketched_hessians)])
        
        # Update model using Newton's method with step size mu (lr)
        for key in self.clients[0].model.state_dict().keys():
            aggregated_model[key] = self.aggregated_model[key] - self.config.lr * torch.linalg.solve(aggregated_hessian, aggregated_grads)
        assert len(self.clients[0].model.state_dict().keys()) == 1, "Only one parameter is supported for FedNS"
        return aggregated_model
    
    def fednew(self, participants_indices, weights):
        assert self.config.model == "logreg_fednl", "FedNew is only supported for logistic regression"
        device = torch.device(f'cuda:0') if torch.cuda.is_available() else torch.device('cpu')
        aggregated_model = {}
        y = sum([self.clients[idx].y.div(len(participants_indices)).to(device) for idx in participants_indices])
        for key in self.clients[0].model.state_dict().keys():
            aggregated_model[key] = self.aggregated_model[key] - y
        for client in self.clients:
            client.lmb += self.config.fednew_rho * (client.y - y)
            client.y = y
        return aggregated_model
    
    def fedfish(self, participants_indices, weights):
        device = torch.device(f'cuda:0') if torch.cuda.is_available() else torch.device('cpu')
        aggregated_model = {}
        state_dicts = [self.clients[idx].model.state_dict() for idx in participants_indices]
        if self.config.use_proxy_data or self.config.fedfish_fisher_shape != "diag":
            raise NotImplementedError("Only diagonal Fisher matrices are supported for FedFish")
        else:
            all_fishers = [self.clients[idx].fisher for idx in participants_indices]
        for key in state_dicts[0].keys():
            if key in self.mismatched_keys:
                continue
            params = torch.stack([state_dict[key].to(device) for state_dict in state_dicts])
            fisher = torch.stack([fisher[key].to(device) for fisher in all_fishers]) + self.config.fedfish_mixing_damping
            coeff = torch.tensor(weights).view(-1, *[1 for _ in range(params.dim() - 1)]).to(device)
            sum_p = params * fisher * coeff
            sum_p = sum_p.sum(0)
            denom = (fisher * coeff).sum(0)
            aggregated_model[key] = sum_p / denom
            if self.config.fedfish_distribute_covs:
                fisher2dist = torch.stack([fisher[key].to(device) for fisher in all_fishers])
                fisher2dist = (fisher2dist * coeff).sum(0)
                for client in self.clients:
                    client.fisher[key] = fisher2dist
        return aggregated_model
    
    def fedlaw(self, participants_indices, weights):
        device = torch.device(f'cuda:0') if torch.cuda.is_available() else torch.device('cpu')
        model = create_model(self.config, self.clients[0].dm.num_labels[self.config.dataset[0]])
        mn2m2pn = []
        for mn, m in model.named_modules():
            for pn, p in m.named_parameters(recurse=False):
                if p is not None:
                    mn2m2pn.append((mn, m, pn))
        for _, m, pn in mn2m2pn:
            delattr(m, pn)
            m.register_buffer(pn, None)
        model.train()
        for idx in participants_indices:
            client = self.clients[idx]
            client.model.to(device)
        optimizees = torch.tensor([torch.log(torch.tensor(j)) for j in weights] + [0.0], device=device, requires_grad=True)
        optimizee_list = [optimizees]
        if self.config.fedlaw_opt == 'adam':
            optimizer = optim.Adam(optimizee_list, lr=self.config.fedlaw_lr,
                                   betas=(self.config.fedlaw_adam_beta1, self.config.fedlaw_adam_beta2))
        elif self.config.fedlaw_opt == 'sgd':
            optimizer = optim.SGD(optimizee_list, lr=self.config.fedlaw_lr, momentum=self.config.fedlaw_sgd_momentum)
        else:
            raise ValueError('Unsupported optimizer for FedLaw')
        if self.config.fedlaw_lr_sched == 'steplr':
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=self.config.fedlaw_steplr_step_size,
                                                  gamma=self.config.fedlaw_steplr_gamma)
        elif self.config.fedlaw_lr_sched == 'none':
            scheduler = None
        else:
            raise ValueError('Unsupported LR scheduler for FedLaw')
        for i in range(len(optimizee_list)):
            optimizee_list[i].grad = torch.zeros_like(optimizee_list[i])
        softmax = torch.nn.Softmax(dim=0)
        for epoch in range(self.config.fedlaw_epoch):
            for inputs in self.proxy_data_loader:
                inputs, _ = prepare_inputs(inputs, device, self.config.model)
                for mn, m, pn in mn2m2pn:
                    for i, idx in enumerate(participants_indices):
                        client = self.clients[idx]
                        module = get_module_by_name(client.model, mn)
                        if not mn + "." + pn in self.mismatched_keys:
                            if i == 0:
                                p = torch.exp(optimizees[-1]) * softmax(optimizees[:-1])[i] * \
                                    module._parameters[pn].detach().clone().requires_grad_(True)
                            else:
                                p = p.add(torch.exp(optimizees[-1]) * softmax(optimizees[:-1])[i]
                                          * module._parameters[pn].detach().clone().requires_grad_(True))
                    setattr(m, pn, p)
                optimizer.zero_grad()
                outputs = model(**inputs)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
            if scheduler is not None:
                scheduler.step()
        aggregated_model = {}
        state_dicts = [self.clients[idx].model.state_dict() for idx in participants_indices]
        print(optimizees)
        for key in state_dicts[0].keys():
            if not key in self.mismatched_keys:
                aggregated_model[key] = torch.exp(optimizees[-1].detach()) * \
                    sum([state_dict[key].mul(softmax(optimizees[:-1].detach())[i]).to(device) for i, state_dict in enumerate(state_dicts)])
        return aggregated_model
    
    def get_proxy_covs(self, participants_indices):
        device = torch.device(f'cuda:0') if torch.cuda.is_available() else torch.device('cpu')
        all_covs = []
        handles = []
        for idx in participants_indices:
            client = self.clients[idx]
            model = client.model
            model.to(device)
            for name, module in model.named_modules():
                if isinstance(module, torch.nn.Linear):
                    handles.append(module.register_forward_hook(self.get_grams_linear_prox(client.id, name)))
                elif isinstance(module, torch.nn.Conv2d):
                    handles.append(module.register_forward_hook(self.get_grams_conv2d_prox(client.id, name)))
                    if "meta_info" not in self.covs[client.id]:
                        self.covs[client.id]["meta_info"] = {"conv_2d": []}
                    elif "conv_2d" not in self.covs[client.id]["meta_info"]:
                        self.covs[client.id]["meta_info"]["conv_2d"] = []
                    self.covs[client.id]["meta_info"]["conv_2d"].append(name)
            model.eval()
            for inputs in self.proxy_data_loader:
                inputs, _ = prepare_inputs(inputs, device, self.config.model)
                model(**inputs)
            all_covs.append(self.covs[client.id])
        for handle in handles:
            handle.remove()
        return all_covs

    def get_grams_linear_prox(self, client_id, name):
        def hook(module, input, output):
            """
            Note: adhere to signature of hook functions
            """
            x = input[0].detach()  # $[b,t,h]
            x = x.view(-1, x.size(-1))
            xtx = torch.matmul(x.transpose(0, 1), x)  # [h,h]
            if name not in self.covs:
                self.covs[client_id][name] = xtx / x.size(0)
                self.xn[client_id][name] = x.size(0)
            else:
                self.covs[client_id][name] = (self.covs[name] * self.xn[name] + xtx) / (x.size(0) + self.xn[name])
                self.xn[client_id][name] += x.size(0)

        return hook
    
    def get_grams_conv2d_prox(self, client_id, name):
        def hook(module, input, output):
            """
            Note: adhere to signature of hook functions
            """
            x = input[0].detach()
            x = im2col_2d(x, module)
            xtx = torch.bmm(x, x.transpose(1, 2)).mean(dim=0)
            if name not in self.covs:
                self.covs[client_id][name] = xtx
                self.xn[client_id][name] = x.size(0)
            else:
                self.covs[client_id][name] = (self.covs[name] * self.xn[name] + xtx) / (x.size(0) + self.xn[name])
                self.xn[client_id][name] += x.size(0)
        
        return hook
    
    def aggregate_adam_statistics(self, participants_indices, weights):
        device = torch.device(f'cuda:0') if torch.cuda.is_available() else torch.device('cpu')
        exp_avgs = {}
        exp_avgs_sq = {}
        for i, idx in enumerate(participants_indices):
            j = 0
            for n, p in self.clients[idx].model.named_parameters():
                if not n in self.mismatched_keys:
                    state = self.clients[idx].optimizer.state[p]
                    if len(state) == 0:
                        continue
                    if not n in exp_avgs:
                        exp_avgs[n] = state['exp_avg'].mul(weights[i]).to(device)
                        exp_avgs_sq[n] = state['exp_avg_sq'].mul(weights[i]).to(device)
                    else:
                        exp_avgs[n].add_(state['exp_avg'].to(device), alpha=weights[i])
                        exp_avgs_sq[n].add_(state['exp_avg_sq'].to(device), alpha=weights[i])
                    j += 1
        return exp_avgs, exp_avgs_sq
    
    def eval_client(self, client, eval_on_test, gpu_index, first=False):
        device = torch.device(f'cuda:{gpu_index}') if torch.cuda.is_available() else torch.device('cpu')
        client.model.to(device)
        client.model.eval()
        metrics = {}
        if self.val_data_loaders and not eval_on_test:
            eval_data_loader = self.val_data_loaders[client.id] if len(self.val_data_loaders) > 1 else self.val_data_loaders[0]
            prefix = "val_"
        elif self.test_data_loaders:
            eval_data_loader = self.test_data_loaders[client.id] if len(self.test_data_loaders) > 1 else self.test_data_loaders[0]
            prefix = "test_"
        else:
            print(f"Warning: no evaluation dataset found for client {self.id}")
            eval_data_loader = None
        if eval_data_loader is not None:
            total_loss = 0.0
            num_data = 0
            all_preds = None
            all_labels = None
            with torch.inference_mode():
                for inputs in eval_data_loader:
                    inputs, labels = prepare_inputs(inputs, device, self.config.model)
                    outputs = client.model(**inputs)
                    total_loss += outputs.loss * labels.numel()
                    num_data += labels.numel()
                    if all_preds is None:
                        all_preds = outputs.logits
                    else:
                        all_preds = torch.cat((all_preds, outputs.logits))
                    if all_labels is None:
                        all_labels = labels
                    else:
                        all_labels = torch.cat((all_labels, labels))
                metrics.update(self.dm.compute_metrics(client.dataset_name, all_preds, all_labels))
            for k in list(metrics):
                metrics[prefix+k] = metrics[k]
                metrics["eval_"+k] = metrics[k]
                del metrics[k]
            metrics[prefix+"loss"] = total_loss.item() / num_data
            metrics["eval_loss"] = total_loss.item() / num_data
        # Log the training loss of the client on whole training data
        # if not first:
        #     total_loss = 0.0
        #     num_data = 0
        #     all_preds = None
        #     all_labels = None
        #     with torch.inference_mode():
        #         for inputs in self.whole_train_data_loader:
        #             inputs, labels = prepare_inputs(inputs, device, self.config.model)
        #             outputs = client.model(**inputs)
        #             total_loss += outputs.loss * labels.numel()
        #             num_data += labels.numel()
        #             if self.config.model == "logreg_fednl":
        #                 outputs_opt = LogisticRegression_FedNL(self.dm.x_opt)(**inputs)
        #             if all_preds is None:
        #                 if self.config.model == "logreg_fednl":
        #                     all_preds = (outputs.logits - outputs_opt.logits) * labels.numel()
        #                 else:
        #                     all_preds = outputs.logits
        #             else:
        #                 if self.config.model == "logreg_fednl":
        #                     all_preds = torch.cat((all_preds, (outputs.logits - outputs_opt.logits) * labels.numel()))
        #                 else:
        #                     all_preds = torch.cat((all_preds, outputs.logits))
        #             if all_labels is None:
        #                 all_labels = labels
        #             else:
        #                 all_labels = torch.cat((all_labels, labels))
        #         metrics.update(self.dm.compute_metrics(client.dataset_name, all_preds, all_labels))
        #     for k in list(metrics):
        #         metrics["global_train_"+k] = metrics[k]
        #         del metrics[k]
        #     metrics["global_train_loss"] = total_loss.item() / num_data
        local_metrics = client.get_local_metrics(device)
        for k, v in local_metrics.items():
            metrics["local_train_"+k] = v
        metrics["lr"] = client.optimizer.param_groups[0]["lr"]
        metrics["communication_cost"] = client.communication_cost
        if self.config.move_to_cpu and self.num_gpus > 0 and (self.config.num_clients > self.config.num_participants
                                                              or self.config.num_participants > self.num_gpus):
            client.model.to(torch.device('cpu'))
        return metrics

    def eval_global_model(self, eval_on_test):
        device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
        global_model = copy.deepcopy(self.clients[0].model)
        global_model.eval()
        for n, p in global_model.named_parameters():
            if n in self.aggregated_model:
                p.data.copy_(self.aggregated_model[n].data)
        global_model.to(device)
        metrics = {}
        eval_prefix = "eval_" if self.config.model != "logreg_fednl" else ""
        data_loaders = []
        for val_data_loader, test_data_loader in zip(self.val_data_loaders, self.test_data_loaders):
            if val_data_loader is not None and not eval_on_test:
                data_loaders.append((val_data_loader, "val_"))
            elif test_data_loader is not None:
                data_loaders.append((test_data_loader, "test_"))
            else:
                data_loaders.append(None)
        if self.config.model == "logreg_fednl":
            data_loaders.append((self.whole_train_data_loader, ""))
        for i, data_loader_prefix in enumerate(data_loaders):
            if data_loader_prefix is not None:
                data_loader = data_loader_prefix[0]
                prefix = data_loader_prefix[1]
                if len(data_loaders) > 1:
                    prefix = f"{self.clients[i].dataset_name}/{prefix}"
                    eval_prefix = f"{self.clients[i].dataset_name}/eval_"
                total_loss = 0.0
                num_data = 0
                all_preds = None
                all_labels = None
                with torch.inference_mode():
                    for inputs in data_loader:
                        inputs, labels = prepare_inputs(inputs, device, self.config.model)
                        outputs = global_model(**inputs)
                        total_loss += outputs.loss * labels.numel()
                        num_data += labels.numel()
                        if self.config.model != "logreg_fednl":
                            if all_preds is None:
                                all_preds = outputs.logits
                            else:
                                all_preds = torch.cat((all_preds, outputs.logits))
                            if all_labels is None:
                                all_labels = labels
                            else:
                                all_labels = torch.cat((all_labels, labels))
                    if self.config.model != "logreg_fednl":
                        metrics.update(self.dm.compute_metrics(self.clients[i].id, all_preds, all_labels))
                for k in list(metrics):
                    metrics[prefix+k] = metrics[k]
                    metrics[eval_prefix+k] = metrics[k]
                    del metrics[k]
                metrics[prefix+"loss"] = total_loss.item() / num_data
                if self.config.model == "logreg_fednl":
                    metrics["||xk - x*||"] = torch.linalg.vector_norm(global_model.x - self.dm.x_opt).item()
                    metrics["|f(xk) - f(x*)|"] = abs(metrics[prefix+"loss"] - self.dm.f_opt)
                else:
                    metrics[eval_prefix+"loss"] = total_loss.item() / num_data
        return metrics

    # DONE: get local training loss and whole training loss of each client
    # TODO: Log f(xk) - f(x*) and ||xk - x*|| for global model xk for logreg
    # TODO: Log fi(xik) - fi(x*) and ||xik - x*|| for local models xik for logreg
    # TODO: Log global train loss for global model and local models
    def evaluate(self, eval_on_test=False):
        metrics = [{} for _ in range(len(self.clients))]
        if self.aggregated_model is None:
            # First evaluation before training
            metrics[0] = self.eval_client(self.clients[0], eval_on_test, 0 if self.num_gpus is not None else None, first=True)
            for i in range(1, len(self.clients)):
                metrics[i] = metrics[0]
                metrics[i]["communication_cost"] = self.clients[i].communication_cost
                local_metrics = self.clients[i].get_local_metrics(torch.device('cuda:0') if torch.cuda.is_available()
                                                                  else torch.device('cpu'))
                for k, v in local_metrics.items():
                    metrics[i]["local_train_"+k] = v
            # num_data = len(self.dm.whole_train_dataset[0])
            # for k in list(metrics[0]):
            #     if k.startswith("local_train_"):
            #         metrics[0]["global_train_"+k[len("local_train_"):]] = 0.0
            #         for i, client in enumerate(self.clients):
            #             metrics[0]["global_train_"+k[len("local_train_"):]] += metrics[i][k] * client.num_data / num_data
            #         for i in range(1, len(self.clients)):
            #             metrics[i]["global_train_"+k[len("local_train_"):]] = metrics[0]["global_train_"+k[len("local_train_"):]]
            if self.config.move_to_cpu and self.num_gpus > 0 and (self.config.num_clients > self.config.num_participants or
                                                                    self.config.num_participants > self.num_gpus):
                for client in self.clients:
                    client.model.to(torch.device('cpu'))
            self.aggregated_model = copy.deepcopy(self.clients[0].model.state_dict())
            if self.config.model == "logreg_fednl":
                total_num_data = sum([client.num_data for client in self.clients])
                global_metric = {"loss": sum([metrics[i]["local_train_loss"] * self.clients[i].num_data / total_num_data
                                              for i in range(len(self.clients))])}
                global_metric["||xk - x*||"] = torch.linalg.vector_norm(self.clients[0].model.x - self.dm.x_opt).item()
                global_metric["|f(xk) - f(x*)|"] = abs(global_metric["loss"] - self.dm.f_opt)
            else:
                global_metric = self.eval_global_model(eval_on_test)
        else:
            if not self.config.sequential:
                # Use a ProcessPool to simulate parallelism
                with ProcessPoolExecutor(max_workers=self.num_gpus) as executor:
                    futures = {executor.submit(self.eval_client, client, eval_on_test,
                                               i % self.num_gpus if self.num_gpus is not None else None):
                            client.id for i, client in enumerate(self.clients)}
                    for future in as_completed(futures):
                        metrics[futures[future]] = future.result()
            else:
                for i, client in enumerate(self.clients):
                    metrics[client.id] = self.eval_client(client, eval_on_test, i % self.num_gpus if self.num_gpus is not None else None)
            global_metric = self.eval_global_model(eval_on_test)
        ret = {}
        if "local_train_loss" in metrics[0]:
            ret = {"local_train_loss_avg": 0.0}
        if "global_train_loss" in metrics[0]:
            ret.update({"global_train_loss_avg": 0.0})
        for i, metric in enumerate(metrics):
            for key, value in metric.items():
                ret[f"Client{i+1}/{key}"] = value
            if "local_train_loss" in metric:
                ret["local_train_loss_avg"] += metric["local_train_loss"] / len(metrics)
            if "global_train_loss" in metric:
                ret["global_train_loss_avg"] += metric["global_train_loss"] / len(metrics)
            if "val_key_score" in metric:
                if "val_key_score_avg" not in ret:
                    ret["val_key_score_avg"] = []
                if "eval_key_score_avg" not in ret:
                    ret["eval_key_score_avg"] = []
                ret["val_key_score_avg"].append(metric["val_key_score"])
                ret["eval_key_score_avg"].append(metric["val_key_score"])
            if "test_key_score" in metric:
                if "test_key_score_avg" not in ret:
                    ret["test_key_score_avg"] = []
                if "eval_key_score_avg" not in ret:
                    ret["eval_key_score_avg"] = []
                ret["test_key_score_avg"].append(metric["test_key_score"])
                ret["eval_key_score_avg"].append(metric["test_key_score"])
            if "val_loss" in metric:
                if "val_loss_avg" not in ret:
                    ret["val_loss_avg"] = []
                if "eval_loss_avg" not in ret:
                    ret["eval_loss_avg"] = []
                ret["val_loss_avg"].append(metric["val_loss"])
                ret["eval_loss_avg"].append(metric["val_loss"])
            if "test_loss" in metric:
                if "test_loss_avg" not in ret:
                    ret["test_loss_avg"] = []
                if "eval_loss_avg" not in ret:
                    ret["eval_loss_avg"] = []
                ret["test_loss_avg"].append(metric["test_loss"])
                ret["eval_loss_avg"].append(metric["test_loss"])
        for key, value in global_metric.items():
            ret["Global/"+key] = value
        if "local_train_loss_avg" in ret and math.isnan(ret["local_train_loss_avg"]):
            print("NaN loss")
            wandb.finish()
            sys.exit("NaN loss")
        for prefix in ["val", "test", "eval"]:
            for key in [prefix+"_key_score_avg", prefix+"_loss_avg"]:
                if key in ret:
                    ret[key] = sum(ret[key]) / len(ret[key])
        return ret
