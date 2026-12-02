"""Grouped independent, validation-selected raw MLPs for the arrival study.

All policies at one budget have equal training counts. Batch matrix multiplications
fit their separate MLPs together; there is no parameter or BatchNorm sharing.
Common initialization and dropout masks pair the randomized training process.
GPU kernels are captured and reused when the sample sizes repeat across splits.
"""
from __future__ import annotations

import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_engines = {}


def clear_model_cache():
    """Release retained graph buffers, e.g. when switching datasets."""
    _engines.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class _Group(nn.Module):
    def __init__(self, models, inputs, classes, hidden, dropout, device):
        super().__init__()
        self.k, self.inputs, self.classes = models, inputs, classes
        self.hidden, self.dropout = hidden, dropout
        self.device = torch.device(device)
        self.compute_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.feature_width = (inputs + 7) // 8 * 8
        output_width = (classes + 7) // 8 * 8
        shapes = {
            "w1": (models, self.feature_width, hidden), "b1": (models, 1, hidden),
            "w2": (models, hidden, hidden), "b2": (models, 1, hidden),
            "w3": (models, hidden, output_width), "b3": (models, 1, output_width),
            "gamma1": (models, hidden), "beta1": (models, hidden),
            "gamma2": (models, hidden), "beta2": (models, hidden),
        }
        for name, shape in shapes.items():
            self.register_parameter(name, nn.Parameter(torch.empty(shape, device=device)))
        for layer in (1, 2):
            self.register_buffer(f"mean{layer}", torch.zeros(models, hidden, device=device))
            self.register_buffer(f"var{layer}", torch.ones(models, hidden, device=device))

    @torch.no_grad()
    def initialize(self, seed):
        # Initialize one genuine MLP, then copy its state into every policy.
        rng = torch.Generator(device="cpu").manual_seed(seed)
        for layer, n_in, n_out in [(1, self.inputs, self.hidden),
                                   (2, self.hidden, self.hidden),
                                   (3, self.hidden, self.classes)]:
            limit = 1 / math.sqrt(n_in)
            w = torch.empty(n_out, n_in).uniform_(-limit, limit, generator=rng).t()
            b = torch.empty(n_out).uniform_(-limit, limit, generator=rng)
            getattr(self, f"w{layer}").zero_()[:, :n_in, :n_out].copy_(w)
            getattr(self, f"b{layer}").zero_()[:, :, :n_out].copy_(b)
        for layer in (1, 2):
            getattr(self, f"gamma{layer}").fill_(1)
            getattr(self, f"beta{layer}").zero_()
            getattr(self, f"mean{layer}").zero_()
            getattr(self, f"var{layer}").fill_(1)

    def forward(self, x, training):
        for layer in (1, 2):
            w = getattr(self, f"w{layer}").to(self.compute_dtype)
            x = torch.bmm(x, w) + getattr(self, f"b{layer}").to(self.compute_dtype)
            n = x.size(1)
            # Treat each (model, hidden unit) pair as an independent BN channel.
            channels = x.transpose(1, 2).reshape(1, self.k*self.hidden, n).contiguous()
            channels = F.batch_norm(
                channels, getattr(self, f"mean{layer}").view(-1),
                getattr(self, f"var{layer}").view(-1),
                getattr(self, f"gamma{layer}").view(-1),
                getattr(self, f"beta{layer}").view(-1), training=training,
            )
            x = channels.reshape(self.k, self.hidden, n).transpose(1, 2).contiguous().relu()
            if training and self.dropout:
                # Paired dropout schedule, independent states/gradients.
                mask = F.dropout(torch.ones_like(x[:1]), self.dropout)
                x = x * mask
        logits = torch.bmm(x, self.w3.to(self.compute_dtype)) + self.b3.to(self.compute_dtype)
        return logits[:, :, :self.classes].float()

    def state_for(self, k, epoch):
        state = {}
        for layer, idx, width, out in [(1,0,self.inputs,self.hidden),
                                       (2,4,self.hidden,self.hidden),(3,8,self.hidden,self.classes)]:
            state[f"layers.{idx}.weight"] = getattr(self,f"w{layer}")[k,:width,:out].T.contiguous()
            state[f"layers.{idx}.bias"] = getattr(self,f"b{layer}")[k,0,:out]
            if layer < 3:
                for dest, source in [("weight","gamma"),("bias","beta"),("running_mean","mean"),("running_var","var")]:
                    state[f"layers.{idx+1}.{dest}"] = getattr(self,f"{source}{layer}")[k]
                state[f"layers.{idx+1}.num_batches_tracked"] = torch.tensor(epoch, dtype=torch.long)
        return {key:value.detach().cpu().clone() for key,value in state.items()}


class _Engine:
    def __init__(self, k, n_train, n_val, inputs, classes, hidden, dropout, lr, device):
        self.device = torch.device(device)
        self.gpu = self.device.type == "cuda"
        self.model = _Group(k, inputs, classes, hidden, dropout, device)
        self.model.initialize(1)
        dtype, padded = self.model.compute_dtype, self.model.feature_width
        self.tx = torch.zeros(k,n_train,padded,dtype=dtype,device=device)
        self.vx = torch.zeros(1,n_val,padded,dtype=dtype,device=device)
        self.ty = torch.zeros(k,n_train,dtype=torch.long,device=device)
        self.vy = torch.zeros(n_val,dtype=torch.long,device=device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, fused=self.gpu)
        self.best_count = torch.full((k,), -1, dtype=torch.long, device=device)
        self.best_epoch = torch.zeros_like(self.best_count)
        self.epoch = torch.zeros((), dtype=torch.long, device=device)
        self.best_loss = torch.full((k,), torch.inf, device=device)
        self.best_state = {name: v.detach().clone() for name,v in self.model.state_dict().items()}
        self.graph = None
        if self.gpu:
            self.optimizer.param_groups[0]["capturable"] = True
            warmup = torch.cuda.Stream(device)
            warmup.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(warmup):
                for _ in range(3):
                    self.step()
            torch.cuda.current_stream(self.device).wait_stream(warmup)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.step()

    def step(self):
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model(self.tx, True)
        k, n, c = logits.shape
        # Per-model mean cross entropy, summed across independent parameters.
        loss = F.cross_entropy(logits.reshape(k*n,c), self.ty.flatten()) * k
        scale = 128 if self.gpu else 1
        (loss * scale).backward()
        if self.gpu:
            torch._foreach_div_([p.grad for p in self.model.parameters()], scale)
        self.optimizer.step()
        with torch.no_grad():
            self.epoch.add_(1)
            logits = self.model(self.vx.expand(k,-1,-1), False)
            correct = (logits.argmax(-1) == self.vy).sum(dim=1)
            loss = -logits.log_softmax(-1).gather(-1,self.vy.view(1,-1,1).expand(k,-1,1)).mean(dim=(1,2))
            better = (correct > self.best_count) | ((correct == self.best_count) & (loss < self.best_loss))
            for name, value in self.model.state_dict().items():
                condition = better.view(k, *([1]*(value.ndim-1)))
                best = self.best_state[name]
                torch.where(condition,value,best,out=best)
            torch.where(better,correct,self.best_count,out=self.best_count)
            torch.where(better,loss,self.best_loss,out=self.best_loss)
            torch.where(better,self.epoch,self.best_epoch,out=self.best_epoch)

    @torch.no_grad()
    def reset(self, x, train, train_y, val, val_y, seed):
        self.model.initialize(seed)
        for values in self.optimizer.state.values():
            for value in values.values():
                if torch.is_tensor(value):
                    value.zero_()
        for buf, src in [(self.tx,x[train]), (self.vx,x[val][None])]:
            buf[..., :self.model.inputs].copy_(torch.as_tensor(src))
        self.ty.copy_(torch.as_tensor(train_y, dtype=torch.long))
        self.vy.copy_(torch.as_tensor(val_y, dtype=torch.long))
        self.best_count.fill_(-1)
        self.best_loss.fill_(torch.inf)
        self.epoch.zero_()
        self.best_epoch.zero_()
        if self.gpu:
            torch.cuda.manual_seed(seed)
        else:
            torch.manual_seed(seed)

    @torch.no_grad()
    def predict(self, x):
        # This is the first forward pass involving arrivals or existing test nodes.
        self.model.load_state_dict(self.best_state)
        result = []
        for start in range(0,len(x),8192):
            xt = torch.as_tensor(x[start:start+8192],dtype=self.model.compute_dtype,device=self.device)
            xt = F.pad(xt,(0,self.model.feature_width - self.model.inputs))
            logits = self.model(xt[None].expand(self.model.k,-1,-1),False)
            result.append(logits.softmax(-1).cpu().numpy())
        return np.concatenate(result,axis=1)


def fit_models(x, y, train_ids, val_ids, seed, device="cpu", *, epochs=300, hidden=64,
               dropout=.5, lr=.01, return_state=False):
    """Fit one MLP per training mask and restore each highest validation checkpoint.

    The training masks must have equal length (all policies at the same budget).
    Seed initializes all masks' models identically. GPU matrix multiplies use
    FP16 with FP32 master parameters, FP32 loss and BatchNorm running estimates.
    training_seconds divides group elapsed time evenly across the independent fits.
    """
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if device.index is None:
            device = torch.device("cuda",torch.cuda.current_device())
    x = np.asarray(x,dtype=np.float32)
    train, val = np.asarray(train_ids,dtype=np.int64), np.asarray(val_ids,dtype=np.int64)
    if train.ndim != 2 or train.shape[1] < 2 or val.ndim != 1 or len(val) < 1 or epochs < 1:
        raise ValueError("Expected one or more equally sized nonempty training masks, validation IDs, and positive epochs")
    train_y, val_y = np.asarray(y)[train], np.asarray(y)[val]
    classes = int(train_y.max())+1
    if val_y.min()<0 or val_y.max() >= classes or train_y.min()<0:
        raise ValueError("Class universe must be covered by training nodes")
    key=(len(train),train.shape[1],len(val),x.shape[1],classes,hidden,dropout,lr,str(device))
    started=time.perf_counter()
    if key not in _engines:
        _engines[key]=_Engine(*key)
    engine=_engines[key]
    engine.reset(x,train,train_y,val,val_y,seed)
    for _ in range(epochs):
        if engine.graph is None:
            engine.step()
        else:
            engine.graph.replay()
    probs=engine.predict(x)
    best_epochs=engine.best_epoch.cpu().numpy()
    accuracies=engine.best_count.cpu().numpy()/len(val)
    if not np.isfinite(probs).all() or not np.all((best_epochs>0)&(best_epochs<=epochs)):
        raise FloatingPointError("Non-finite model output or invalid checkpoint")
    seconds=(time.perf_counter()-started)/len(train)
    params=(x.shape[1]+1)*hidden+(hidden+1)*hidden+(hidden+1)*classes+4*hidden
    result=[]
    for i in range(len(train)):
        row=dict(probabilities=probs[i],best_epoch=int(best_epochs[i]),
                 validation_accuracy=float(accuracies[i]),training_seconds=seconds,parameters=params)
        if return_state:
            row["state"]=engine.model.state_for(i,best_epochs[i])
        result.append(row)
    return result
