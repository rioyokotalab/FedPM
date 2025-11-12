import torch
from torch import Tensor
from torch.optim.optimizer import Optimizer
from typing import List, Optional, Tuple
import torch.nn as nn


class LTDA(Optimizer):
    def __init__(self, params, lr=1e-3, rho=0.01, eps=1e-8, weight_decay=0.0, 
                 max_grad_norm=-1.0, *, maximize: bool = False):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= rho:
            raise ValueError(f"Invalid rho value: {rho}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        
        defaults = dict(lr=lr, rho=rho, eps=eps, weight_decay=weight_decay,
                       max_grad_norm=max_grad_norm, maximize=maximize)
        super(LTDA, self).__init__(params, defaults)
    
    def __setstate__(self, state):
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault('maximize', False)
    
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        
        # First pass: collect all parameters and their gradients
        all_params = []
        all_grads = []
        param_shapes = []
        param_numel = []
        
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                
                all_params.append(p)
                all_grads.append(p.grad.view(-1))
                param_shapes.append(p.shape)
                param_numel.append(p.numel())
        
        if len(all_grads) == 0:
            return loss
        
        # Concatenate all gradients into a single vector
        flat_grad = torch.cat(all_grads)
        
        # To compute V = ∂g[0]/∂w, we need gradients with computation graph
        # We'll collect the gradients again but with gradient computation enabled
        with torch.enable_grad():
            # Collect gradients with their computation graph
            grads_with_graph = []
            for p in all_params:
                if p.grad is not None:
                    # Clone the gradient and enable grad
                    grad_with_graph = p.grad.clone().requires_grad_(True)
                    grads_with_graph.append(grad_with_graph.view(-1))
            
            # Concatenate to get flat gradient with computation graph
            flat_grad_with_graph = torch.cat(grads_with_graph)
            
            # Get the first element g[0]
            g0 = flat_grad_with_graph[0]
            
            # Compute V = ∂g[0]/∂w using autograd
            # Note: we need to pass the original parameters, not the gradients
            V_list = torch.autograd.grad(
                outputs=g0,
                inputs=all_params,
                retain_graph=True,
                create_graph=False,
                allow_unused=True
            )
            
            # Handle None gradients and flatten
            V_parts = []
            for v, p in zip(V_list, all_params):
                if v is None:
                    V_parts.append(torch.zeros(p.numel(), device=p.device, dtype=p.dtype))
                else:
                    V_parts.append(v.view(-1))
            
            V = torch.cat(V_parts)
        
        # Compute Hessian diagonal approximation: Σ_approx = (V ⊙ V) / V[0]
        V0 = V[0]
        if V0 == 0:
            V0 = self.defaults['eps']
        
        sigma_approx = (V * V) / V0
        
        # Apply preconditioning: w_new = w - η(Σ_approx + ρI)^(-1)g
        offset = 0
        param_idx = 0
        
        # First compute all preconditioned gradients
        preconditioned_grads = []
        for group in self.param_groups:
            rho = group['rho']
            maximize = group['maximize']
            weight_decay = group['weight_decay']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                # Get the gradient slice for this parameter
                grad_slice = flat_grad[offset:offset + param_numel[param_idx]]
                if maximize:
                    grad_slice = -grad_slice
                
                # Add weight decay to gradient (L2 regularization)
                if weight_decay != 0:
                    grad_slice = grad_slice + weight_decay * p.data.view(-1)
                
                # Get the sigma slice for this parameter
                sigma_slice = sigma_approx[offset:offset + param_numel[param_idx]]
                
                # Compute preconditioned gradient
                preconditioned_grad = grad_slice / (sigma_slice + rho)
                preconditioned_grads.append(preconditioned_grad)
                
                offset += param_numel[param_idx]
                param_idx += 1
        
        # Apply gradient clipping if needed
        offset = 0
        param_idx = 0
        for group in self.param_groups:
            max_grad_norm = group['max_grad_norm']
            lr = group['lr']
            
            # Compute total norm of preconditioned gradients for this group if clipping is enabled
            if max_grad_norm > 0:
                total_norm = 0.0
                group_param_indices = []
                for i, p in enumerate(group['params']):
                    if p.grad is None:
                        continue
                    group_param_indices.append(param_idx)
                    total_norm += preconditioned_grads[param_idx].norm(2).item() ** 2
                    param_idx += 1
                
                total_norm = total_norm ** 0.5
                
                # Apply clipping factor
                clip_coef = max_grad_norm / (total_norm + 1e-6)
                clip_coef = min(clip_coef, 1.0)
                
                # Apply clipped updates
                for idx in group_param_indices:
                    p = all_params[idx]
                    clipped_update = lr * clip_coef * preconditioned_grads[idx]
                    p.data.add_(clipped_update.view_as(p), alpha=-1)
            else:
                # No clipping, apply updates directly
                for i, p in enumerate(group['params']):
                    if p.grad is None:
                        continue
                    update = lr * preconditioned_grads[param_idx]
                    p.data.add_(update.view_as(p), alpha=-1)
                    param_idx += 1
        
        return loss