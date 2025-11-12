from collections.abc import Mapping
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from data_manager.data_utils import get_random_batch
from model import LogisticRegression_FedNL, create_model  # Utility function to create a model
from utils import get_optimizer, get_scheduler, get_data_loader, im2col_2d, reduce_non_diag, prepare_inputs  # Utility functions
from data_manager import logreg_tasks
import asdl

class Client:
    def __init__(self, id, dm, config, model=None):
        self.id = id
        self.config = config
        self.dm = dm
        if len(config.dataset) == 1:
            self.dataset_name = config.dataset[0]
        else:
            # If multiple datasets are specified, assign one task to each client
            assert len(config.dataset) == config.num_clients
            self.dataset_name = config.dataset[self.id]
        self.state = dict(step=0)
        self.num_examples_seen = 0
        if self.config.algorithm in ["regmean", "kfac"]:
            self.covs = {}
            self.xn = {}
            self.handles = []
        elif self.config.algorithm == "fedfish":
            self.fisher = {}
        if self.config.regmean_precondition_local_grad or self.config.fedfish_precondition_local_grad \
            or (self.config.kfac_precondition_local_grad and not self.config.kfac_use_asdl):
            self.preconditioner = {}

        # Set up the dataset manager for the client
        self.train_dataset = self.dm.train_dataset[self.id]
        self.num_data = len(self.train_dataset)
        if self.id == 0 or len(self.config.dataset) > 1:
            self.val_dataset, self.test_dataset = self.dm.val_dataset[self.id], self.dm.test_dataset[self.id]
        else:
            self.val_dataset, self.test_dataset = None, None

        self.train_data_loader = get_data_loader(self.train_dataset, self.config.batch_size, self.config.seed,
                                                 self.dm.collate_fn, shuffle=True, drop_last=False, sequential=self.config.sequential)
        self.eval_data_loader = self.test_data_loader = None
        if self.val_dataset is not None and (not hasattr(self.val_dataset, 'features') or
                                              ({"label", "labels", "labels_ids"} & set(self.val_dataset.features))):
            self.eval_data_loader = get_data_loader(self.val_dataset, self.config.eval_batch_size, self.config.seed,
                                                    self.dm.collate_fn, shuffle=False, drop_last=False, sequential=self.config.sequential)
        if self.test_dataset is not None and (not hasattr(self.test_dataset, 'features') or
                                              ({"label", "labels", "labels_ids"} & set(self.test_dataset.features))):
            self.test_data_loader = get_data_loader(self.test_dataset, self.config.eval_batch_size, self.config.seed,
                                                    self.dm.collate_fn, shuffle=False, drop_last=False, sequential=self.config.sequential)

        self.inner_loop = self.config.inner_loop
        if self.inner_loop <= 0:
            self.inner_loop = len(self.train_data_loader) * self.config.inner_epoch

        # Set up the model for the client
        self.model = model
        if self.model is None:
            self.model = self.initialize_model()
        
        if self.config.algorithm == "kfac" and self.config.kfac_use_asdl:
            if self.config.kfac_compute_on_whole_data:
                # Make sure no preconditioner update happens internally
                preconditioner_upd_interval = self.config.communication_rounds * self.inner_loop + 100
                curvature_upd_interval = 1
                ema_decay = 1
            else:
                preconditioner_upd_interval = self.config.kfac_preconditioner_interval
                curvature_upd_interval = self.config.kfac_cov_interval
                ema_decay = 1 - self.config.kfac_ema_decay
            preconditioner_config = asdl.PreconditioningConfig(preconditioner_upd_interval=preconditioner_upd_interval,
                                                               curvature_upd_interval=curvature_upd_interval,
                                                               data_size=self.config.batch_size,
                                                               damping=self.config.kfac_precondition_damping,
                                                               ema_decay=ema_decay,
                                                               ignore_modules=[nn.BatchNorm1d,nn.BatchNorm2d,nn.BatchNorm3d,
                                                                               nn.LayerNorm,nn.GroupNorm])
            self.grad_maker = asdl.KfacGradientMaker(self.model, preconditioner_config, fisher_type=self.config.kfac_fisher_type)

        self.communication_cost = 0.0

        if self.config.algorithm == "scaffold":
            self.c_local = copy.deepcopy(self.model.state_dict())
            for key in self.c_local.keys():
                self.c_local[key] = 0
        
        if self.config.algorithm == "fednew":
            self.y = 0
            self.lmb = 0

        # Set up the optimizer
        self.optimizer = get_optimizer(self.model.parameters(), config)

        # Set up the learning rate scheduler if specified
        self.scheduler = get_scheduler(self.optimizer, len(self.train_data_loader), config) if config.lr_scheduler != "none" else None

    def initialize_model(self):
        # Initialize the model
        param_init = None
        if self.config.model == "logreg_fednl":
            param_init = self.dm.x_init.clone()
        model = create_model(self.config, self.dm.num_labels[self.dataset_name], param_init=param_init)
        return model

    def init_train(self, round_number=None):
        self.communication_cost += sum([param.element_size() * param.nelement() for param in self.model.parameters()])
        device = next(self.model.parameters()).device
        if self.config.algorithm == "regmean":
            reset = False
            if self.config.regmean_precondition_local_grad and self.config.regmean_compute_on_whole_data and \
                not self.config.regmean_precondition_skip_first_round:
                if len(self.covs) == 0:
                    reset = True
                    if self.config.regmean_compute_on_whole_data:
                        self._regmean_compute_on_whole_data()
                    else:
                        raise NotImplementedError("Preconditioning not implemented for the specified configuration")
                for n, cov in self.covs.items():
                    if isinstance(cov, dict):
                        continue
                    if self.config.regmean_reduce_nondiag >= 0.0:
                        cov_reg = reduce_non_diag(cov, a=self.config.regmean_reduce_nondiag)
                    elif self.config.regmean_precondition_damping > 0.0:
                        cov_reg = cov.add(torch.diag_embed(torch.full((cov.size(0),), self.config.regmean_precondition_damping, device=device)))
                    try:
                        u = torch.linalg.cholesky(cov_reg)
                        cov_inv = torch.cholesky_inverse(u)
                    except:
                        try:
                            cov_inv = torch.inverse(cov_reg)
                        except:
                            cov_inv = torch.eye(cov.size(0), device=device)
                    self.preconditioner[n+'.weight'] = cov_inv
            if self.config.regmean_reset_covs or reset:
                self.covs = {}
                self.xn = {}
        elif self.config.algorithm == "kfac":
            reset = False
            if self.config.kfac_precondition_local_grad and self.config.kfac_compute_on_whole_data:
                if len(self.covs) == 0:
                    reset = True
                    if self.config.kfac_compute_on_whole_data:
                        self._kfac_compute_on_whole_data()
                    else:
                        raise NotImplementedError("Preconditioning not implemented for the specified configuration")
                if self.config.kfac_use_asdl:
                    self.grad_maker.update_preconditioner()
                else:
                    for n, cov in self.covs.items():
                        if n == "meta_info":
                            continue
                        damping_A = damping_B = self.config.kfac_precondition_damping
                        if self.config.kfac_precondition_damping > 0.0:
                            A_eig_mean = cov['A'].trace() / cov['A'].size(0)
                            B_eig_mean = cov['B'].trace() / cov['B'].size(0)
                            pi = torch.square(A_eig_mean / B_eig_mean)
                            if pi != 0 and pi != float('inf'):
                                r = self.config.kfac_precondition_damping ** 0.5
                                damping_A = r * pi
                                damping_B = r / pi
                        diag = torch.diagonal(cov['A'])
                        diag += damping_A
                        try:
                            u = torch.linalg.cholesky(cov['A'])
                            cov_inv = torch.cholesky_inverse(u)
                        except:
                            try:
                                cov_inv = torch.inverse(cov['A'])
                            except:
                                cov_inv = torch.eye(cov['A'].size(0), device=device)
                        self.preconditioner[n] = {'A': cov_inv}
                        diag -= damping_A
                        diag = torch.diagonal(cov['B'])
                        diag += damping_B
                        try:
                            u = torch.linalg.cholesky(cov['B'])
                            cov_inv = torch.cholesky_inverse(u)
                        except:
                            try:
                                cov_inv = torch.inverse(cov['B'])
                            except:
                                cov_inv = torch.eye(cov['B'].size(0), device=device)
                        self.preconditioner[n]['B'] = cov_inv
                        diag -= damping_B
            if self.config.kfac_reset_covs or reset:
                if self.config.kfac_use_asdl:
                    self.grad_maker._scale_fisher(0.0)
                self.covs = {}
                self.xn = {}
        elif self.config.algorithm == "fedfish":
            reset = False
            if self.config.fedfish_precondition_local_grad and self.config.fedfish_compute_on_whole_data and \
                not self.config.fedfish_precondition_skip_first_round:
                if len(self.fisher) == 0:
                    reset = True
                    if self.config.fedfish_compute_on_whole_data:
                        self._fedfish_compute_on_whole_data()
                    else:
                        raise NotImplementedError("Preconditioning not implemented for the specified configuration")
                for n, cov in self.fisher.items():
                    if self.config.fedfish_precondition_damping > 0.0:
                        cov_reg = cov.add(self.config.fedfish_precondition_damping).to(device)
                    if self.config.fedfish_fisher_shape == "diag":
                        cov_inv = 1.0 / cov_reg
                    else:
                        raise NotImplementedError("Preconditioning not implemented for the specified configuration")
                    self.preconditioner[n] = cov_inv
            if self.config.fedfish_reset_covs or reset:
                self.fisher = {}

    def train(self, c_global=None, round_number=None):
        # Training logic for the node
        self.init_train(round_number)
        if self.config.algorithm == "fedprox":
            global_model_collector = []
            for param in self.model.parameters():
                global_model_collector.append(param.detach().clone())
        elif self.config.algorithm == "scaffold":
            global_param = copy.deepcopy(self.model.state_dict())
        self.model.train()
        data_loader = self.train_data_loader
        
        while True:
            for inputs in data_loader:
                inputs, labels = prepare_inputs(inputs, next(self.model.parameters()).device, self.config.model)

                self.num_examples_seen += self.dm.count_examples(labels)

                # Perform any startup operations before the forward pass
                self._startup()

                if self.config.algorithm == "kfac" and self.config.kfac_use_asdl \
                    and not self.config.kfac_compute_on_whole_data and self.config.kfac_precondition_local_grad:
                    self.optimizer.zero_grad(set_to_none=True)
                    inputs.pop('labels', None)
                    dummy_y = self.grad_maker.setup_model_call(self.model, **inputs)
                    self.grad_maker.setup_logits_repr(dummy_y.logits)
                    self.grad_maker.setup_loss_call(self.dm.loss_func, dummy_y.logits, labels)
                    _, loss = self.grad_maker.forward_and_backward()
                else:
                    # Forward pass
                    if self.config.algorithm == "fedprox" and self.config.model == "logreg_fednl":
                        inputs["reg"] = False
                    outputs = self.model(**inputs)
                    loss = outputs.loss

                    if self.config.algorithm == "fedprox":
                        fedprox_reg = 0.0
                        for p, g in zip(self.model.parameters(), global_model_collector):
                            fedprox_reg += 0.5 * self.config.fedprox_mu * (torch.norm(p - g)**2)
                        loss += fedprox_reg

                    # Backward pass
                    if self.config.algorithm == "kfac" and self.state["step"] % self.config.kfac_cov_interval == 0 \
                        and not self.config.kfac_use_asdl:
                        self.optimizer.zero_grad()
                        if self.config.kfac_fisher_type == "fisher_mc":
                            y_sample = self.dm.model_prob_sample(outputs.logits)
                            loss_sample = self.dm.loss_func(outputs.logits, y_sample, reduction='sum')
                            loss_sample.backward(retain_graph=True)
                            self._teardown()
                            self.optimizer.zero_grad()
                            loss.backward()
                        elif self.config.kfac_fisher_type == "fisher_emp":
                            loss.mul(labels.numel()).backward()
                            self._teardown()
                    else:
                        self.optimizer.zero_grad()
                        loss.backward()
                        self._teardown()

                    # Perform any operations before the optimizer step
                    if (self.config.algorithm == "regmean" and self.config.regmean_precondition_local_grad) or \
                        (self.config.algorithm == "fedfish" and self.config.fedfish_precondition_local_grad) or \
                            (self.config.algorithm == "kfac" \
                             and self.config.kfac_precondition_local_grad and not self.config.kfac_use_asdl):
                        self.precondition()
                    elif self.config.algorithm == "kfac" and self.config.kfac_use_asdl \
                        and self.config.kfac_precondition_local_grad and self.config.kfac_compute_on_whole_data:
                        self.grad_maker.precondition()
                    
                    if self.config.model == "logreg_fednl" and self.config.algorithm in ["newton", "fednl", "fednew", "fedns"]:
                        self.hessian = self.model.hessian(inputs['x'], labels)
                        if self.config.algorithm == "fednew":
                            self.y = torch.linalg.solve((self.hessian +
                                                         (self.config.fednew_alpha + self.config.fednew_rho) *
                                                         torch.eye(self.hessian.size(0), device=self.hessian.device)),
                                                         (self.model.x.grad - self.lmb + self.config.fednew_rho * self.y))
                        if self.config.algorithm == "newton":
                            # Precondition the gradient with the Hessian
                            self.model.x.grad.copy_(torch.linalg.solve(self.hessian, self.model.x.grad))
                        if self.config.algorithm == "fedns":
                            # Generate sketch matrix
                            d = self.hessian.size(0)
                            m = self.config.fedns_sketch_size
                            if self.config.fedns_sketch_method == "gaussian":
                                S = torch.randn(m, d, device=self.hessian.device) / math.sqrt(m)
                            else:  # rademacher
                                S = ((torch.randn(m, d, device=self.hessian.device) > 0).float() * 2 - 1) / math.sqrt(m)
                            # Compute sketched Hessian
                            # try:
                            sqrt_hessian = torch.linalg.cholesky(self.hessian)
                            self.sketched_hessian = S @ sqrt_hessian
                            # except:
                            #     # If Cholesky fails, use matrix square root via eigendecomposition
                            #     eigvals, eigvecs = torch.linalg.eigh(self.hessian)
                            #     eigvals = torch.clamp(eigvals, min=1e-10)  # Ensure positive eigenvalues
                            #     sqrt_hessian = eigvecs @ torch.diag(torch.sqrt(eigvals)) @ eigvecs.T
                            #     self.sketched_hessian = S @ sqrt_hessian

                # Clip gradients if specified
                if self.config.max_grad_norm > 0 and not self.config.algorithm == "ltda":
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)

                # Update parameters
                if self.config.algorithm == "fedsophia":
                    self.optimizer.step(bs=self.config.fedsophia_hess_batch_size)
                    if self.state["step"] % self.config.fedsophia_hess_interval == 0 and (self.state["step"]+1) % self.inner_loop != 0:
                        self.optimizer.zero_grad()
                        X, Y = get_random_batch(self.train_dataset, self.config.fedsophia_hess_batch_size)
                        inputs, labels = prepare_inputs((X, Y), next(self.model.parameters()).device, self.config.model)
                        outputs = self.model(x=inputs['x'])
                        with torch.no_grad():
                            y_sample = self.dm.model_prob_sample(outputs.logits)
                        loss_sample = self.dm.loss_func(outputs.logits, y_sample)
                        loss_sample.backward()
                        if self.config.max_grad_norm > 0:
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                        self.optimizer.update_hessian()
                elif not self.config.algorithm in ["fednl", "fednew", "fedns"]:
                    self.optimizer.step()

                if self.config.algorithm == "scaffold":
                    with torch.no_grad():
                        for n, p in self.model.named_parameters():
                            p.data.copy_(p.data - self.config.lr * (c_global[n] - self.c_local[n]))

                # Update learning rate if scheduler is set
                if self.scheduler:
                    self.scheduler.step()
                
                self.state["step"] += 1
                if self.state["step"] % self.inner_loop == 0:
                    break
            
            if self.state["step"] % self.inner_loop == 0:
                break

        if self.config.algorithm == "scaffold":
            c_new = copy.deepcopy(self.c_local)
            self.c_delta = copy.deepcopy(c_new)
            local_param = copy.deepcopy(self.model.state_dict())
            for key in self.c_local.keys():
                c_new[key] = c_new[key] - c_global[key] + (global_param[key] - local_param[key]) / (self.inner_loop * self.config.lr)
                self.c_delta[key] = c_new[key] - self.c_local[key]
            self.c_local = c_new
            self.communication_cost += sum([param.element_size() * param.nelement() for param in self.model.parameters()])

        self.before_aggregate(round_number)

        # Return the state of the model and the loss for logging
        return self.model.state_dict(), loss.item()

    # Precondition local gradients
    def precondition(self):
        compute_on_whole_data  = (self.config.algorithm == "regmean" and self.config.regmean_compute_on_whole_data) or \
            (self.config.algorithm == "fedfish" and self.config.fedfish_compute_on_whole_data) or \
                (self.config.algorithm == "kfac" and self.config.kfac_compute_on_whole_data)
        if len(self.preconditioner) == 0 and compute_on_whole_data:
            return
        elif len(self.preconditioner) == 0 or (not compute_on_whole_data and
            ((self.config.algorithm == "regmean" and self.state["step"] % self.config.regmean_preconditioner_interval == 0) or
            (self.config.algorithm == "fedfish" and self.state["step"] % self.config.fedfish_preconditioner_interval == 0) or
            (self.config.algorithm == "kfac" and self.state["step"] % self.config.kfac_preconditioner_interval == 0))):
            self.preconditioner_update()
        with torch.no_grad():
            if self.config.algorithm in ["regmean", "fedfish"]:
                for n, p in self.model.named_parameters():
                    if n in self.preconditioner:
                        if self.config.algorithm == "regmean":
                            p.grad.copy_(torch.matmul(p.grad.flatten(start_dim=1), self.preconditioner[n]).view_as(p))
                        elif self.config.algorithm == "fedfish":
                            p.grad.copy_(torch.mul(self.preconditioner[n], p.grad))
            elif self.config.algorithm == "kfac":
                for n, m in self.model.named_modules():
                    if n in self.preconditioner:
                        vec_weight_2d = m.weight.grad.view(self.preconditioner[n]['B'].size(0), -1)
                        m.weight.grad.copy_(
                            self.preconditioner[n]['B'].mm(vec_weight_2d).mm(self.preconditioner[n]['A']).view_as(m.weight.grad))
                        if hasattr(m, 'bias') and m.bias is not None and m.bias.requires_grad:
                            m.bias.grad.copy_(self.preconditioner[n]['B'].mv(m.bias.grad))

    def preconditioner_update(self):
        device = next(self.model.parameters()).device
        if self.config.algorithm == "regmean":
            for n, cov in self.covs.items():
                if isinstance(cov, dict):
                    continue
                if self.config.regmean_reduce_nondiag >= 0.0:
                    cov_reg = reduce_non_diag(cov, a=self.config.regmean_reduce_nondiag)
                elif self.config.regmean_precondition_damping > 0.0:
                    cov_reg = cov.add(torch.diag_embed(torch.full((cov.size(0),), self.config.regmean_precondition_damping, device=device)))
                try:
                    u = torch.linalg.cholesky(cov_reg)
                    cov_inv = torch.cholesky_inverse(u)
                except:
                    try:
                        cov_inv = torch.inverse(cov_reg)
                    except:
                        print(f"Error inverting preconditioner for {n}. Using identity matrix.")
                        cov_inv = torch.eye(cov.size(0), device=device)
                self.preconditioner[n+'.weight'] = cov_inv
        elif self.config.algorithm == "kfac":
            for n, cov in self.covs.items():
                if n == "meta_info":
                    continue
                damping_A = damping_B = self.config.kfac_precondition_damping
                if self.config.kfac_precondition_damping > 0.0:
                    A_eig_mean = cov['A'].trace() / cov['A'].size(0)
                    B_eig_mean = cov['B'].trace() / cov['B'].size(0)
                    pi = torch.square(A_eig_mean / B_eig_mean)
                    if pi != 0 and pi != float('inf'):
                        r = self.config.kfac_precondition_damping ** 0.5
                        damping_A = r * pi
                        damping_B = r / pi
                diag = torch.diagonal(cov['A'])
                diag += damping_A
                try:
                    u = torch.linalg.cholesky(cov['A'])
                    cov_inv = torch.cholesky_inverse(u)
                except:
                    try:
                        cov_inv = torch.inverse(cov['A'])
                    except:
                        print(f"Error inverting preconditioner A for {n}. Using identity matrix.")
                        cov_inv = torch.eye(cov['A'].size(0), device=device)
                self.preconditioner[n] = {'A': cov_inv}
                diag -= damping_A
                diag = torch.diagonal(cov['B'])
                diag += damping_B
                try:
                    u = torch.linalg.cholesky(cov['B'])
                    cov_inv = torch.cholesky_inverse(u)
                except:
                    try:
                        cov_inv = torch.inverse(cov['B'])
                    except:
                        print(f"Error inverting preconditioner B for {n}. Using identity matrix.")
                        cov_inv = torch.eye(cov['B'].size(0), device=device)
                self.preconditioner[n]['B'] = cov_inv
                diag -= damping_B
        elif self.config.algorithm == "fedfish":
            for n, cov in self.fisher.items():
                if self.config.fedfish_precondition_damping > 0.0:
                    cov_reg = cov.add(self.config.fedfish_precondition_damping).to(device)
                if self.config.fedfish_fisher_shape == "diag":
                    cov_inv = 1.0 / cov_reg
                else:
                    raise NotImplementedError("Preconditioning not implemented for the specified configuration")

    def _startup(self):
        # Perform any startup operations before the forward pass
        if self.config.algorithm == "regmean":
            self._regmean_startup()
        elif self.config.algorithm == "kfac" and not self.config.kfac_use_asdl:
            self._kfac_extend()
        else:
            return
    
    def _regmean_startup(self):
        # Perform any startup operations before the forward pass for regmean
        current_step = self.state["step"]
        if self.config.use_proxy_data or self.config.regmean_compute_on_whole_data:
            return
        elif self.config.regmean_ema_decay > 0:
            do_extend = ((self.config.regmean_cov_interval > 0 and 
                        ((self.config.regmean_cov_interval == 1 and current_step == 0) or 
                        (self.config.regmean_cov_interval != 1 and current_step % self.config.regmean_cov_interval == 0))) or
                        (self.config.regmean_cov_interval <= 0 and
                            ((self.config.regmean_update_steps_before_aggregate >= self.inner_loop and current_step == 0) or
                            (self.config.regmean_update_steps_before_aggregate < self.inner_loop and
                            self.inner_loop - (current_step % self.inner_loop) == self.config.regmean_update_steps_before_aggregate))))
        else:
            do_extend = ((current_step + 1) % self.inner_loop == 0)
        if do_extend:
            self._regmean_extend()

    # Use hook to compute FOOF matrices
    def _regmean_extend(self):
        for name, module in self.model.named_modules():
            if isinstance(module, torch.nn.Linear):
                handle = module.register_forward_hook(self.get_grams_linear(name))
                self.handles.append(handle)
            elif isinstance(module, torch.nn.Conv2d):
                handle = module.register_forward_hook(self.get_grams_conv2d(name))
                self.handles.append(handle)
                if "meta_info" not in self.covs:
                    self.covs["meta_info"] = {"conv_2d": []}
                elif "conv_2d" not in self.covs["meta_info"]:
                    self.covs["meta_info"]["conv_2d"] = []
                self.covs["meta_info"]["conv_2d"].append(name)

    # FOOF computation for Linear layers
    def get_grams_linear(self, name):
        def hook(module, input, output):
            """
            Note: adhere to signature of hook functions
            """
            x = input[0].detach()  # $[b,t,h]
            x = x.view(-1, x.size(-1))
            xtx = torch.matmul(x.transpose(0, 1), x)  # [h,h]
            if name not in self.covs or (self.config.regmean_ema_decay <= 0 and not self.config.regmean_compute_on_whole_data):
                self.covs[name] = xtx / x.size(0)
                self.xn[name] = x.size(0)
            elif self.config.regmean_ema_decay > 0:
                self.covs[name] = self.covs[name] * self.config.regmean_ema_decay + xtx / x.size(0) * (1 - self.config.regmean_ema_decay)
            elif self.config.regmean_compute_on_whole_data:
                self.covs[name] = (self.covs[name] * self.xn[name] + xtx) / (self.xn[name] + x.size(0))
                self.xn[name] += x.size(0)
            else:
                raise ValueError("Invalid configuration for regmean")

        return hook
    
    # FOOF computation for Conv2d layers
    def get_grams_conv2d(self, name):
        def hook(module, input, output):
            """
            Note: adhere to signature of hook functions
            """
            x = input[0].detach()
            x = im2col_2d(x, module)
            out_size = x.shape[-1]
            # num_data = x.shape[0]
            # m = x.transpose(0, 1).flatten(start_dim=1)
            # xtx = torch.bmm(x, x.transpose(1, 2)).mean(dim=0)
            xtx = torch.bmm(x, x.transpose(1, 2)).sum(dim=0).div(out_size)
            # xtx = torch.matmul(m, m.T).div(out_size * num_data)
            if name not in self.covs or (self.config.regmean_ema_decay <= 0 and not self.config.regmean_compute_on_whole_data):
                # self.covs[name] = xtx
                # self.xn[name] = x.size(0) * x.size(2)
                self.covs[name] = xtx / x.size(0)
                self.xn[name] = x.size(0)
            elif self.config.regmean_ema_decay > 0:
                self.covs[name] = self.covs[name] * self.config.regmean_ema_decay + xtx * (1 - self.config.regmean_ema_decay)
            elif self.config.regmean_compute_on_whole_data:
                # self.covs[name] = (self.covs[name] * self.xn[name] + xtx) / (self.xn[name] + x.size(0) * x.size(2))
                # self.xn[name] += x.size(0) * x.size(2)
                self.covs[name] = (self.covs[name] * self.xn[name] + xtx) / (self.xn[name] + x.size(0))
                self.xn[name] += x.size(0)
            else:
                raise ValueError("Invalid configuration for regmean")
        
        return hook

    def _kfac_startup(self):
        # Perform any startup operations before the forward pass for kfac
        current_step = self.state["step"]
        if self.config.kfac_use_asdl or self.config.kfac_compute_on_whole_data:
            return
        else:
            do_extend = ((self.config.kfac_cov_interval == 1 and current_step == 0) or 
                        (self.config.kfac_cov_interval > 1 and current_step % self.config.kfac_cov_interval == 0))
        if do_extend:
            self._kfac_extend()

    def _kfac_extend(self):
        for name, module in self.model.named_modules():
            if isinstance(module, torch.nn.Linear):
                handle = module.register_forward_hook(self.get_kron_A_linear(name))
                self.handles.append(handle)
                handle = module.register_full_backward_hook(self.get_kron_B_linear(name))
                self.handles.append(handle)
            elif isinstance(module, torch.nn.Conv2d):
                handle = module.register_forward_hook(self.get_kron_A_conv2d(name))
                self.handles.append(handle)
                handle = module.register_full_backward_hook(self.get_kron_B_conv2d(name))
                self.handles.append(handle)

    def get_kron_A_linear(self, name):
        def hook(module, input, output):
            """
            Note: adhere to signature of hook functions
            """
            x = input[0].detach()  # $[b,t,h]
            x = x.view(-1, x.size(-1))
            xtx = torch.matmul(x.transpose(0, 1), x)  # [h,h]
            if name not in self.covs:
                self.covs[name] = {'A': xtx / x.size(0)}
                self.xn[name] = {'A': x.size(0)}
            elif 'A' not in self.covs[name]:
                self.covs[name]['A'] = xtx / x.size(0)
                self.xn[name]['A'] = x.size(0)
            elif self.config.kfac_ema_decay > 0:
                self.covs[name]['A'] = self.covs[name]['A'] * self.config.kfac_ema_decay + \
                    xtx / x.size(0) * (1 - self.config.kfac_ema_decay)
            elif self.config.kfac_compute_on_whole_data:
                self.covs[name]['A'] = (self.covs[name]['A'] * self.xn[name]['A'] + xtx) / (self.xn[name]['A'] + x.size(0))
                self.xn[name]['A'] += x.size(0)
            else:
                raise ValueError("Invalid configuration for kfac")

        return hook
    
    def get_kron_B_linear(self, name):
        def hook(module, unused, out_grads):
            g = out_grads[0].detach()
            if g.ndim > 2:
                g = g.flatten(end_dim=g.ndim - 2)
            gtg = torch.matmul(g.T, g)
            if name not in self.covs:
                self.covs[name] = {'B': gtg / g.size(0)}
                self.xn[name] = {'B': g.size(0)}
            elif 'B' not in self.covs[name]:
                self.covs[name]['B'] = gtg / g.size(0)
                self.xn[name]['B'] = g.size(0)
            elif self.config.kfac_ema_decay > 0:
                self.covs[name]['B'] = self.covs[name]['B'] * self.config.kfac_ema_decay + \
                    gtg / g.size(0) * (1 - self.config.kfac_ema_decay)
            elif self.config.kfac_compute_on_whole_data:
                self.covs[name]['B'] = (self.covs[name]['B'] * self.xn[name]['B'] + gtg) / (self.xn[name]['B'] + g.size(0))
                self.xn[name]['B'] += g.size(0)
            else:
                raise ValueError("Invalid configuration for kfac")
        return hook
    
    def get_kron_A_conv2d(self, name):
        def hook(module, input, output):
            """
            Note: adhere to signature of hook functions
            """
            x = input[0].detach()
            x = im2col_2d(x, module)
            out_size = x.shape[-1]
            m = x.transpose(0, 1).flatten(start_dim=1)
            xtx = torch.matmul(m, m.T).div(out_size)
            # xtx = torch.matmul(m, m.T).div(out_size * num_data)
            if name not in self.covs:
                self.covs[name] = {'A': xtx / x.size(0)}
                self.xn[name] = {'A': x.size(0)}
            elif 'A' not in self.covs[name]:
                self.covs[name]['A'] = xtx / x.size(0)
                self.xn[name]['A'] = x.size(0)
            elif self.config.kfac_ema_decay > 0:
                self.covs[name]['A'] = self.covs[name]['A'] * self.config.kfac_ema_decay + \
                    xtx / x.size(0) * (1 - self.config.kfac_ema_decay)
            elif self.config.kfac_compute_on_whole_data:
                self.covs[name]['A'] = (self.covs[name]['A'] * self.xn[name]['A'] + xtx) / (self.xn[name]['A'] + x.size(0))
                self.xn[name]['A'] += x.size(0)
            else:
                raise ValueError("Invalid configuration for kfac")
        
        return hook
    
    def get_kron_B_conv2d(self, name):
        def hook(module, unused, out_grads):
            g = out_grads[0].detach()
            g = g.flatten(start_dim=2)
            m = g.transpose(0, 1).flatten(start_dim=1)
            gtg = torch.matmul(m, m.T)
            if name not in self.covs:
                self.covs[name] = {'B': gtg / g.size(0)}
                self.xn[name] = {'B': g.size(0)}
            elif 'B' not in self.covs[name]:
                self.covs[name]['B'] = gtg / g.size(0)
                self.xn[name]['B'] = g.size(0)
            elif self.config.kfac_ema_decay > 0:
                self.covs[name]['B'] = self.covs[name]['B'] * self.config.kfac_ema_decay + \
                    gtg / g.size(0) * (1 - self.config.kfac_ema_decay)
            elif self.config.kfac_compute_on_whole_data:
                self.covs[name]['B'] = (self.covs[name]['B'] * self.xn[name]['B'] + gtg) / (self.xn[name]['B'] + g.size(0))
                self.xn[name]['B'] += g.size(0)
            else:
                raise ValueError("Invalid configuration for kfac")
        return hook
    
    def _teardown(self):
        # Perform any teardown operations after the forward pass
        if self.config.algorithm == "regmean":
            self._regmean_teardown()
        elif self.config.algorithm == "kfac" and not self.config.kfac_use_asdl:
            self._kfac_teardown()
        else:
            return
    
    def _regmean_teardown(self):
        # Perform any teardown operations after the forward pass for regmean
        current_step = self.state["step"]
        if self.config.use_proxy_data or self.config.regmean_compute_on_whole_data:
            return
        elif self.config.regmean_ema_decay > 0:
            remove_handles = ((self.config.regmean_cov_interval > 0 and
                            ((self.config.regmean_cov_interval == 1 and
                                (current_step + 1) == self.config.communication_rounds * self.inner_loop) or
                                (self.config.regmean_cov_interval != 1 and len(self.handles) > 0))) or
                                (self.config.regmean_cov_interval <= 0 and
                                ((self.config.regmean_update_steps_before_aggregate >= self.inner_loop and
                                    (current_step + 1) == self.config.communication_rounds * self.inner_loop) or
                                    (self.config.regmean_update_steps_before_aggregate < self.inner_loop and
                                    (current_step + 1) % self.inner_loop == 0))))
        else:
            remove_handles = ((current_step + 1) % self.inner_loop == 0)
        if remove_handles:
            for handle in self.handles:
                handle.remove()
            self.handles = []

    def _kfac_teardown(self):
        # Perform any teardown operations after the forward pass for kfac
        current_step = self.state["step"]
        if self.config.kfac_use_asdl or self.config.kfac_compute_on_whole_data:
            return
        else:
            remove_handles = ((self.config.kfac_cov_interval == 1 and
                                (current_step + 1) == self.config.communication_rounds * self.inner_loop) or
                                (self.config.kfac_cov_interval > 1 and len(self.handles) > 0))
        if remove_handles:
            for handle in self.handles:
                handle.remove()
            self.handles = []
    
    def before_aggregate(self, round_number=None):
        # Perform any operations before the aggregation step
        self.communication_cost += sum([param.element_size() * param.nelement() for param in self.model.parameters()])
        if self.config.algorithm == "regmean" and self.config.regmean_compute_on_whole_data:
            # Check if we should compute covs this round based on frequency
            should_compute = True
            if round_number is not None and hasattr(self.config, 'regmean_cov_compute_frequency'):
                # Compute covs only when round_number is divisible by frequency
                # Using 1-based round numbering for this check
                should_compute = ((round_number + 1) % self.config.regmean_cov_compute_frequency) == 0
            
            if should_compute:
                self._regmean_compute_on_whole_data()
            if self.config.mixing_override not in ["fedavg", "feddisco"]:
                self.communication_cost += sum([cov.element_size() * cov.nelement()
                                                for cov in self.covs.values() if not isinstance(cov, dict)])
        elif self.config.algorithm == "fedfish" and self.config.fedfish_compute_on_whole_data:
            # Skip Fisher computation in the first round if configured to do so
            if not (self.config.fedfish_precondition_skip_first_round and round_number == 0):
                self._fedfish_compute_on_whole_data()
            self.communication_cost += sum([cov.element_size() * cov.nelement() for cov in self.fisher.values()])
        elif self.config.algorithm == "kfac":
            if self.config.kfac_compute_on_whole_data:
                self._kfac_compute_on_whole_data()
            if self.config.kfac_use_asdl:
                for name, module in self.model.named_modules():
                    fisher = getattr(module, self.grad_maker.fisher_maker.config.fisher_attr, None)
                    if fisher is None:
                        continue
                    if name not in self.covs:
                        self.covs[name] = {'A': fisher.kron.A, 'B': fisher.kron.B}
                    else:
                        self.covs[name]['A'] = fisher.kron.A
                        self.covs[name]['B'] = fisher.kron.B
            if self.config.mixing_override not in ["fedavg", "feddisco"]:
                self.communication_cost += sum([cov['A'].element_size() * cov['A'].nelement()
                                                + cov['B'].element_size() * cov['B'].nelement() for cov in self.covs.values()])
        elif self.config.algorithm in ["newton", "fednl", "fedns"]:
            if self.config.mixing_override not in ["fedavg", "feddisco"]:
                if self.config.algorithm == "fedns":
                    # FedNS sends sketched Hessian (m x d matrix)
                    self.communication_cost += self.sketched_hessian.element_size() * self.sketched_hessian.nelement()
                else:
                    self.communication_cost += self.hessian.element_size() * self.hessian.nelement()
        else:
            return
    
    def _regmean_compute_on_whole_data(self):
        # Perform any operations before the aggregation step for regmean
        self.model.eval()
        self._regmean_extend()
        if self.config.regmean_cov_batch_size == -1:
            data_loader = self.train_data_loader
        else:
            assert self.config.regmean_cov_batch_size > 0 and self.config.regmean_cov_batch_size <= len(self.train_dataset)
            subset_indices = torch.randperm(len(self.train_dataset))[:self.config.regmean_cov_batch_size]
            subset_dataset = torch.utils.data.Subset(self.train_dataset, subset_indices)
            data_loader = get_data_loader(subset_dataset, self.config.batch_size, self.config.seed,
                                         self.dm.collate_fn, shuffle=False, drop_last=False, sequential=self.config.sequential)
        with torch.inference_mode():
            for inputs in data_loader:
                inputs, _ = prepare_inputs(inputs, next(self.model.parameters()).device, self.config.model)
                self.model(inputs['x'])
        for handle in self.handles:
            handle.remove()
        self.handles = []
    
    def _kfac_compute_on_whole_data(self):
        # Perform any operations before the aggregation step for kfac
        self.model.eval()
        if self.config.kfac_cov_batch_size == -1:
            data_loader = self.train_data_loader
            data_size = len(self.train_dataset)
        else:
            assert self.config.kfac_cov_batch_size > 0 and self.config.kfac_cov_batch_size <= len(self.train_dataset)
            subset_indices = torch.randperm(len(self.train_dataset))[:self.config.kfac_cov_batch_size]
            subset_dataset = torch.utils.data.Subset(self.train_dataset, subset_indices)
            data_loader = get_data_loader(subset_dataset, self.config.batch_size, self.config.seed,
                                         self.dm.collate_fn, shuffle=False, drop_last=False, sequential=self.config.sequential)
            data_size = self.config.kfac_cov_batch_size
        if not self.config.kfac_use_asdl:
            self._kfac_extend()            
        # batch = 0
        for inputs in data_loader:
            inputs, labels = prepare_inputs(inputs, next(self.model.parameters()).device, self.config.model)
            if self.config.kfac_use_asdl:
                self.optimizer.zero_grad(set_to_none=True)
                inputs.pop('labels', None)
                dummy_y = self.grad_maker.setup_model_call(self.model, **inputs)
                self.grad_maker.setup_logits_repr(dummy_y.logits)
                self.grad_maker.setup_loss_call(self.dm.loss_func, dummy_y.logits, labels)
                self.grad_maker.update_curvature()
                for name, module in self.model.named_modules():
                    fisher = getattr(module, self.grad_maker.fisher_maker.config.fisher_attr, None)
                    if fisher is None:
                        continue
                    if name not in self.covs:
                        self.covs[name] = {'A': fisher.kron.A.clone(), 'B': fisher.kron.B.clone()}
                    else:
                        self.covs[name]['A'] += fisher.kron.A
                        self.covs[name]['B'] += fisher.kron.B
                # batch += 1
            else:
                outputs = self.model(inputs['x'])
                with torch.no_grad():
                    if self.config.kfac_fisher_type == "fisher_mc":
                        y_sample = self.dm.model_prob_sample(outputs.logits)
                    elif self.config.kfac_fisher_type == "fisher_emp":
                        y_sample = labels
                    else:
                        raise ValueError(f"Invalid Fisher type for kfac: {self.config.kfac_fisher_type}")
                loss_sample = self.dm.loss_func(outputs.logits, y_sample, reduction='sum')
                loss_sample.backward()
        for name, module in self.model.named_modules():
            if name in self.covs:
                self.covs[name]['A'] *= self.config.batch_size / data_size
                self.covs[name]['B'] *= self.config.batch_size / data_size
                fisher = getattr(module, self.grad_maker.fisher_maker.config.fisher_attr)
                fisher.kron.A = self.covs[name]['A']
                fisher.kron.B = self.covs[name]['B']
        for handle in self.handles:
            handle.remove()
        self.handles = []
    
    def _fedfish_compute_on_whole_data(self):
        # Perform any operations before the aggregation step for fedfish
        self.model.eval()
        data_loader = self.train_data_loader
        batch_num = len(data_loader)
        if self.config.fedfish_fisher_type == "batch_emp" and self.config.fedfish_fisher_shape == "diag":
            self.optimizer.zero_grad()
            for inputs in data_loader:
                inputs, _ = prepare_inputs(inputs, next(self.model.parameters()).device, self.config.model)
                outputs = self.model(**inputs)
                outputs.loss.backward()
            self.fisher = {n: (p.grad.detach()**2)/batch_num for n, p in self.model.named_parameters()}
        else:
            raise NotImplementedError("Fisher computation not implemented for the specified configuration")

    def update_model(self, new_model):
        # Update the model parameters with the aggregated parameters
        with torch.no_grad():
            for n, p in self.model.named_parameters():
                if n in new_model:
                    p.data.copy_(new_model[n].data)

    def update_adam_statistics(self, exp_avgs, exp_avgs_sq):
        # Update the Adam statistics with the aggregated statistics
        for n, p in self.model.named_parameters():
            if n in exp_avgs:
                state = self.optimizer.state[p]
                if len(state) == 0:
                    continue
                state['exp_avg'].copy_(exp_avgs[n])
                state['exp_avg_sq'].copy_(exp_avgs_sq[n])
    
    def get_local_metrics(self, device):
        total_loss = 0.0
        num_data = 0
        all_preds = None
        all_labels = None
        self.model.to(device)
        self.model.eval()
        metrics = {}
        with torch.inference_mode():
            for inputs in self.train_data_loader:
                inputs, labels = prepare_inputs(inputs, device, self.config.model)
                outputs = self.model(**inputs)
                total_loss += outputs.loss * labels.numel()
                num_data += labels.numel()
                if self.config.model != "logreg_fednl":
                    if self.config.model == "logreg_fednl":
                        outputs_opt = LogisticRegression_FedNL(self.dm.x_opt)(**inputs)
                    if all_preds is None:
                        if self.config.model == "logreg_fednl":
                            all_preds = (outputs.loss - outputs_opt.loss) * labels.numel()
                        else:
                            all_preds = outputs.logits
                    else:
                        if self.config.model == "logreg_fednl":
                            all_preds = torch.cat((all_preds, (outputs.loss - outputs_opt.loss) * labels.numel()))
                        else:
                            all_preds = torch.cat((all_preds, outputs.logits))
                    if all_labels is None:
                        all_labels = labels
                    else:
                        all_labels = torch.cat((all_labels, labels))
            if self.config.model != "logreg_fednl":
                metrics.update(self.dm.compute_metrics(self.dataset_name, all_preds, all_labels))
        metrics["loss"] = total_loss.item() / num_data
        return metrics
