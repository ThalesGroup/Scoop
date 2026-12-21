r"""
PyTorch implementation of the Scoop optimizer (Algorithm 1 in [1]).

Scoop is a second-order stochastic mirror descent algorithm that uses a (biased) Hutchinson estimator of the diagonal of the Hessian matrix to precondition the gradient.
The mirror map is chosen to be the $\ell_{1+\epsilon}$ norm to encourage sparsity in the parameters.

This code is a originally a fork from the second-order stochastic optimization algorithm: Sophia [2]

[1] https://eprint.iacr.org/2025/498
[2] https://arxiv.org/pdf/2305.14342
"""



import torch
from torch import Tensor
from torch.optim.optimizer import Optimizer
from typing import List


ESTIMATOR_SCALES = {
    'classic': 1.0,            # Rademacher: unbiased estimator (Definition 1)
    'biased_hutchinson': 0.9,  # scaled Rademacher: biased, lower variance estimator (Theorem 3)
    'low_variance': 0.9,       # former name of 'biased_hutchinson'
}

HESSIAN_FLOOR = 1e-15


class Scoop(Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.965, 0.99), rho=1.0,
         weight_decay=0, *, maximize: bool = False, estimator='biased_hutchinson', hessian_iter=5, eps=0.1):
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter at index 1: {}".format(betas[1]))
        if not 0.0 < rho:
            raise ValueError("Invalid rho value: {}".format(rho))
        if not 0.0 <= weight_decay:
            raise ValueError("Invalid weight_decay value: {}".format(weight_decay))
        if estimator not in ESTIMATOR_SCALES:
            raise ValueError("Invalid estimator: {}, must be one of {}".format(estimator, list(ESTIMATOR_SCALES)))
        if not 1 <= hessian_iter:
            raise ValueError("Invalid hessian_iter value: {}".format(hessian_iter))
        if not 0.0 < eps:
            raise ValueError("Invalid eps value: {}".format(eps))
        defaults = dict(lr=lr, betas=betas, rho=rho,
                        weight_decay=weight_decay,
                        maximize=maximize, estimator=estimator,
                        hessian_iter=hessian_iter, eps=eps)
        super(Scoop, self).__init__(params, defaults)

    def __setstate__(self, state):
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault('maximize', False)
            group.setdefault('eps', 0.1)
        state_values = list(self.state.values())
        step_is_tensor = (len(state_values) != 0) and torch.is_tensor(state_values[0]['step'])
        if not step_is_tensor:
            for s in state_values:
                s['step'] = torch.tensor(float(s['step']))

    def _init_state(self, p):
        state = self.state[p]
        if len(state) == 0:
            state['step'] = torch.tensor(0.)
            state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
        if 'hessian' not in state:
            state['hessian'] = torch.zeros_like(p, memory_format=torch.preserve_format)
        return state

    @torch.no_grad()
    def hutchinson_hessian(self):
        params = []
        scales = []
        beta2s = []
        n_iter = 1
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                params.append(p)
                scales.append(ESTIMATOR_SCALES[group['estimator']])
                beta2s.append(group['betas'][1])
                n_iter = max(n_iter, group['hessian_iter'])
        if len(params) == 0:
            return

        diff_idx = [i for i, p in enumerate(params) if p.grad.requires_grad]
        if len(diff_idx) == 0:
            raise RuntimeError('The gradients have no graph, hence the Hessian cannot be estimated. '
                               'Call loss.backward(create_graph=True) before hutchinson_hessian().')
        diff_params = [params[i] for i in diff_idx]
        diff_grads = [params[i].grad for i in diff_idx]

        estimates = [torch.zeros_like(p, memory_format=torch.preserve_format) for p in params]
        for it in range(n_iter):
            vs = []
            for i in diff_idx:
                v = torch.randint(0, 2, params[i].shape, device=params[i].device) * 2 - 1
                vs.append(v.to(params[i].dtype) * scales[i])
            Hvs = torch.autograd.grad(diff_grads, diff_params, grad_outputs=vs,
                                      retain_graph=it < n_iter - 1, allow_unused=True)
            for i, v, Hv in zip(diff_idx, vs, Hvs):
                if Hv is not None:
                    estimates[i].addcmul_(v, Hv, value=1 / n_iter)

        for p, estimate, beta2 in zip(params, estimates, beta2s):
            state = self._init_state(p)
            state['hessian'].mul_(beta2).add_(estimate, alpha=1 - beta2)
            # breaks the reference cycle between the parameter and its gradient
            p.grad.detach_()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params_with_grad = []
            grads = []
            exp_avgs = []
            state_steps = []
            hessian = []
            beta1, beta2 = group['betas']

            for p in group['params']:
                if p.grad is None:
                    continue
                params_with_grad.append(p)
                if p.grad.is_sparse:
                    raise RuntimeError('Scoop does not support sparse gradients')
                grads.append(p.grad)
                state = self._init_state(p)
                exp_avgs.append(state['exp_avg'])
                state_steps.append(state['step'])
                hessian.append(state['hessian'])

            scoop(params_with_grad,
                  grads,
                  exp_avgs,
                  hessian,
                  state_steps,
                  beta1=beta1,
                  beta2=beta2,
                  rho=group['rho'],
                  lr=group['lr'],
                  weight_decay=group['weight_decay'],
                  maximize=group['maximize'],
                  eps=group['eps'])

        return loss

def scoop(params: List[Tensor],
          grads: List[Tensor],
          exp_avgs: List[Tensor],
          hessian: List[Tensor],
          state_steps: List[Tensor],
          *,
          beta1: float,
          beta2: float,
          rho: float,
          lr: float,
          weight_decay: float,
          maximize: bool,
          eps: float):

    if not all(isinstance(t, torch.Tensor) for t in state_steps):
        raise RuntimeError("API has changed, `state_steps` argument must contain a list of singleton tensors")

    func = _single_tensor_scoop
    func(params,
         grads,
         exp_avgs,
         hessian,
         state_steps,
         beta1=beta1,
         beta2=beta2,
         rho=rho,
         lr=lr,
         weight_decay=weight_decay,
         maximize=maximize,
         eps=eps)

def _single_tensor_scoop(params: List[Tensor],
                         grads: List[Tensor],
                         exp_avgs: List[Tensor],
                         hessian: List[Tensor],
                         state_steps: List[Tensor],
                         *,
                         beta1: float,
                         beta2: float,
                         rho: float,
                         lr: float,
                         weight_decay: float,
                         maximize: bool,
                         eps: float):
    for i, param in enumerate(params):
        grad = grads[i] if not maximize else -grads[i]
        hess = hessian[i] if not maximize else -hessian[i]
        exp_avg = exp_avgs[i]
        step_t = state_steps[i]
        if torch.is_complex(param):
            grad = torch.view_as_real(grad)
            exp_avg = torch.view_as_real(exp_avg)
            hess = torch.view_as_real(hess)
            param = torch.view_as_real(param)
        step_t += 1
        param.mul_(1 - lr * weight_decay)   # + lambda*||w||_2^2
        exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
        ratio = (exp_avg.abs() / (rho * hess).clamp(min=HESSIAN_FLOOR)).clamp(None, 1)
        # step in the dual space
        dual = (
            param.abs().pow(eps).mul(param.sign()).mul(1 + eps)
            .add(exp_avg.sign().mul(ratio), alpha=-lr)
        )
        # projection back onto the primal space
        param.copy_(dual.div(1 + eps).abs().pow(1 / eps).mul(dual.sign()))
