"""Model interfaces for audited training; original numeric topology retained.

The numerical MLP is the supplied LayerNorm/128/ReLU/Dropout/128/ReLU/head.
The optional SNN encoder uses snnTorch, explicitly required only for SNN modes.
CNN is capacity matched in learned conv/linear/GRU dimensions, not in operation count.
"""
from __future__ import annotations
import torch
from torch import nn

class TrainingFeatureStandardization(nn.Module):
    """Feature-wise constants fitted on training samples; preserves per-row level."""
    def __init__(self,in_dim):
        super().__init__();self.register_buffer('mean',torch.zeros(in_dim));self.register_buffer('std',torch.ones(in_dim))
    def forward(self,x):return (x-self.mean)/self.std

class NumericBranch(nn.Module):
    def __init__(self,in_dim,quantile=False,d=128,input_normalization="layernorm"):
        super().__init__();self.quantile=quantile
        if input_normalization not in ['layernorm','train_standard']:raise ValueError('Unknown input normalization')
        norm=nn.LayerNorm(in_dim) if input_normalization=='layernorm' else TrainingFeatureStandardization(in_dim)
        self.net=nn.Sequential(norm,nn.Linear(in_dim,d),nn.ReLU(),nn.Dropout(.1),nn.Linear(d,d),nn.ReLU())
        self.head=nn.Linear(d,12 if quantile else 4)
    def forward(self,x):
        f=self.net(x);raw=self.head(f)
        if self.quantile:
            raw=raw.reshape(-1,4,3);y=torch.sort(raw,dim=-1).values
        else:y=raw
        return y,f,raw

class DenseTemporalEncoder(nn.Module):
    def __init__(self,channels=2,d=128,gru_h=128,img_size=64):
        super().__init__()
        self.conv1=nn.Conv2d(channels,16,3,padding=1);self.conv2=nn.Conv2d(16,32,3,padding=1)
        self.fc=nn.Linear(32*(img_size//4)**2,d);self.gru=nn.GRU(d,gru_h,batch_first=True);self.proj=nn.Linear(gru_h,d)
        self.pool=nn.MaxPool2d(2);self.act=nn.ReLU()
    def forward(self,x,T=4):
        b,w,c,h,k=x.shape;z=x.reshape(b*w,c,h,k)
        z=self.pool(self.act(self.conv1(z)));z=self.pool(self.act(self.conv2(z)))
        z=self.act(self.fc(z.flatten(1))).reshape(b,w,-1);z,_=self.gru(z)
        return self.proj(z[:,-1])

class SpikingTemporalEncoder(nn.Module):
    def __init__(self,channels=2,d=128,gru_h=128,img_size=64,beta=.95):
        super().__init__()
        try:
            import snntorch as snn
            from snntorch import surrogate
        except ImportError as e:
            raise RuntimeError('SNN mode requires snntorch. Numeric and CNN modes do not.') from e
        grad=surrogate.fast_sigmoid(slope=25)
        self.conv1=nn.Conv2d(channels,16,3,padding=1);self.conv2=nn.Conv2d(16,32,3,padding=1)
        self.fc=nn.Linear(32*(img_size//4)**2,d);self.pool=nn.MaxPool2d(2)
        self.lif1=snn.Leaky(beta=beta,spike_grad=grad,threshold=1.,reset_mechanism='subtract')
        self.lif2=snn.Leaky(beta=beta,spike_grad=grad,threshold=1.,reset_mechanism='subtract')
        self.lif3=snn.Leaky(beta=beta,spike_grad=grad,threshold=1.,reset_mechanism='subtract')
        self.gru=nn.GRU(d,gru_h,batch_first=True);self.proj=nn.Linear(gru_h,d);self.d=d
    def forward(self,x,T=4):
        b,w,c,h,k=x.shape
        m1=x.new_zeros(b,16,h,k);m2=x.new_zeros(b,32,h//2,k//2);m3=x.new_zeros(b,self.d)
        feats=[]
        for j in range(w):
            acc=x.new_zeros(b,self.d)
            for _ in range(T):
                s1,m1=self.lif1(self.conv1(x[:,j]),m1)
                s2,m2=self.lif2(self.conv2(self.pool(s1)),m2)
                s3,m3=self.lif3(self.fc(self.pool(s2).flatten(1)),m3);acc=acc+s3
            feats.append(acc/T)
        f,_=self.gru(torch.stack(feats,dim=1));return self.proj(f[:,-1])

class ForecastModel(nn.Module):
    def __init__(self,in_dim,mode='numeric',quantile=False,encoder='snn',channels=2,img_size=64,
                 motion_aware=True,gate_bias=-2.2,t_steps=4,input_normalization='layernorm'):
        super().__init__();self.mode=mode;self.quantile=quantile;self.t_steps=t_steps;self.motion_aware=motion_aware
        self.num=NumericBranch(in_dim,quantile=quantile,input_normalization=input_normalization) if mode!='image_only' else None;self.frozen_numeric=False
        out=12 if quantile else 4
        if mode!='numeric':
            cls=SpikingTemporalEncoder if encoder=='snn' else DenseTemporalEncoder
            self.img=cls(channels=channels,img_size=img_size)
            width=128 if mode=='image_only' else 256
            self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128),nn.ReLU(),nn.Linear(128,out))
            if mode in ['residual_gated','residual_pretrained']:
                self.gate=nn.Sequential(nn.Linear(258 if motion_aware else 256,64),nn.ReLU(),nn.Linear(64,1))
                self.gate_bias=nn.Parameter(torch.tensor(gate_bias))
    def freeze_numeric(self):
        self.num.requires_grad_(False);self.num.eval();self.frozen_numeric=True
    def train(self,mode=True):
        super().train(mode)
        if self.frozen_numeric:self.num.eval()
        return self
    def forward(self,xnum,ximg=None,r=None,r_mu=0.,r_std=1.):
        base,nf,nraw=self.num(xnum) if self.num is not None else (None,None,None)
        if self.mode=='numeric':return {'prediction':base,'raw':nraw,'base':base}
        if ximg is None:raise ValueError('Image tensor required')
        vf=self.img(ximg,T=self.t_steps)
        f=vf if self.mode=='image_only' else torch.cat([vf,nf],dim=1)
        raw=self.head(f);alpha=None;delta=None
        if self.quantile:raw=raw.reshape(-1,4,3)
        if self.mode.startswith('residual'):
            delta=raw
            if self.mode=='residual_ungated':alpha=raw.new_ones(len(raw))
            else:
                gi=f
                if self.motion_aware:
                    if r is None:raise ValueError('Preforecast variability required')
                    rate=ximg.mean(dim=(1,2,3,4))
                    proxy=torch.clamp((r-r_mu)/(r_std+1e-6),-2,4)
                    gi=torch.cat([f,rate[:,None],proxy[:,None]],1)
                alpha=torch.sigmoid(self.gate(gi).squeeze(1)+self.gate_bias)
            a=alpha[:,None,None] if self.quantile else alpha[:,None]
            raw=base+a*delta
        prediction=torch.sort(raw,dim=-1).values if self.quantile else raw
        return {'prediction':prediction,'raw':raw,'base':base,'alpha':alpha,'delta':delta}
