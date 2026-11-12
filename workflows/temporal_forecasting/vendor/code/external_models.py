"""Clean-room, explicitly adapted published baselines. See SOURCE_MAPPING.md.

Not author code, not an exact reproduction, and not a claim of current SOTA.
All tensor shapes, unspecified choices and task adaptations are documented.
"""
from __future__ import annotations
import math
import torch
from torch import nn


class FeatureStandardizer(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.register_buffer('mean', torch.zeros(width))
        self.register_buffer('std', torch.ones(width))
    def forward(self, x):
        return (x - self.mean) / self.std


class ChannelAttention(nn.Module):
    """Two dense channel maps with ReLU and terminal sigmoid, Figure 1."""
    def __init__(self, channels):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.weights = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.ReLU(),
                                     nn.Conv2d(channels, channels, 1), nn.ReLU(), nn.Sigmoid())
    def forward(self, x):
        return x * self.weights(self.gap(x))


class WACNNAdapted(nn.Module):
    """Jonathan et al. 2024, adapted to current 64px frame + 9 common features.

    Fig. 1/2: five 2-convolution+pool blocks, channels 32/64/128/256/512.
    Sec. III: two serial channel gates; two 512-unit numeric dense layers.
    Sec. IV/V: visual dropout=0.5. Visual dense width=512 and attention
    hidden width=C are explicit reconstruction choices, not reported facts.
    The 4-output head replaces the paper's scalar 10-minute target.
    """
    def __init__(self, in_dim=9, image_size=64):
        super().__init__()
        if image_size % 32:
            raise ValueError('Five pools require an image size divisible by 32')
        self.normalizer = FeatureStandardizer(in_dim)
        layers=[]; previous=3
        for channels in [32,64,128,256,512]:
            layers.extend([nn.Conv2d(previous,channels,3,padding=1),nn.ReLU(),
                           nn.Conv2d(channels,channels,3,padding=1),nn.ReLU(),nn.MaxPool2d(2)])
            previous=channels
        self.visual = nn.Sequential(*layers, ChannelAttention(512), ChannelAttention(512))
        self.visual_fc = nn.Sequential(nn.Flatten(),nn.Dropout(.5),
            nn.Linear(512*(image_size//32)**2,512),nn.ReLU(),nn.Dropout(.5))
        self.numeric = nn.Sequential(nn.Linear(in_dim,512),nn.ReLU(),nn.Linear(512,512),nn.ReLU())
        self.output = nn.Linear(1024,4)
    def forward(self, x, images, r=None, r_mu=0., r_std=1.):
        if images.ndim==5:
            images=images[:,-1]  # Published single-frame input, not a fabricated sequence encoder.
        vf=self.visual_fc(self.visual(images));nf=self.numeric(self.normalizer(x))
        pred=self.output(torch.cat([vf,nf],dim=1))
        return {'prediction':pred,'raw':pred,'base':None}


def positional_encoding(position, width, base):
    """Sine/cosine PE; Eq. 7 uses base=2*history_length, not 10000."""
    position=position.to(torch.float32)
    divisor=torch.pow(position.new_tensor(float(base)),torch.arange(0,width,2,device=position.device)/width)
    phase=position[...,None]/divisor
    out=torch.zeros(*position.shape,width,device=position.device,dtype=position.dtype)
    out[...,0::2]=torch.sin(phase);out[...,1::2]=torch.cos(phase)
    return out


class SparseSelfAttention(nn.Module):
    """Exact Eq. 3 max-minus-mean query scores for short histories.

    Selected queries attend all keys; unselected queries use mean-V context.
    Computes the full tiny score matrix for ranking: no O(L log L) claim.
    Uses a deterministic full-key ranking, not random sampled-key Informer code.
    """
    def __init__(self, width=128, heads=8, factor=2, dropout=.1):
        super().__init__()
        if width%heads:raise ValueError('Width must be divisible by heads')
        self.heads=heads;self.dim=width//heads;self.factor=factor
        self.qkv=nn.Linear(width,3*width);self.output=nn.Linear(width,width)
        self.dropout=nn.Dropout(dropout)
    def forward(self,x):
        b,l,d=x.shape
        q,k,v=self.qkv(x).reshape(b,l,3,self.heads,self.dim).permute(2,0,3,1,4).unbind(0)
        scores=(q@k.transpose(-1,-2))/math.sqrt(self.dim)
        relevance=scores.max(-1).values-scores.mean(-1)
        count=min(l,max(1,math.ceil(self.factor*math.log(max(l,2)))))
        ix=relevance.topk(count,dim=-1).indices
        active=self.dropout(torch.softmax(scores.gather(2,ix[...,None].expand(-1,-1,-1,l)),dim=-1))@v
        context=v.mean(2,keepdim=True).expand(-1,-1,l,-1).clone()
        context.scatter_(2,ix[...,None].expand(-1,-1,-1,self.dim),active)
        return self.output(context.transpose(1,2).reshape(b,l,d))


class HistoryBlock(nn.Module):
    def __init__(self,width,heads,factor,stride,dropout):
        super().__init__()
        self.att=SparseSelfAttention(width,heads,factor,dropout)
        self.norm1=nn.LayerNorm(width);self.norm2=nn.LayerNorm(width);self.norm3=nn.LayerNorm(width)
        self.ff=nn.Sequential(nn.Linear(width,4*width),nn.GELU(),nn.Dropout(dropout),nn.Linear(4*width,width))
        self.conv=nn.Conv1d(width,width,3,padding=1)
        self.pool=nn.MaxPool1d(3,stride=stride,padding=1)
        self.drop=nn.Dropout(dropout)
    def forward(self,x):
        x=self.norm1(x+self.drop(self.att(x)))
        x=self.norm2(x+self.drop(self.ff(x)))
        return self.norm3(self.pool(torch.nn.functional.elu(self.conv(x.transpose(1,2)))).transpose(1,2))


class CrossModalBlock(nn.Module):
    def __init__(self,width,heads,dropout):
        super().__init__()
        self.att=nn.MultiheadAttention(width,heads,dropout=dropout,batch_first=True)
        self.n1=nn.LayerNorm(width);self.n2=nn.LayerNorm(width);self.drop=nn.Dropout(dropout)
        self.ff=nn.Sequential(nn.Linear(width,4*width),nn.GELU(),nn.Dropout(dropout),nn.Linear(4*width,width))
    def forward(self,target,source):
        y=self.att(target,source,source,need_weights=False)[0]
        y=self.n1(target+self.drop(y))
        return self.n2(y+self.drop(self.ff(y)))


class TMMFAdapted(nn.Module):
    """Liu et al., Applied Energy 342 (2023) 121160, structural adaptation.

    Retains Farneback flow -> per-frame ViT, sparse history encoding/distilling,
    bidirectional cross-attention and one-pass decoder with historical start tokens.
    Common inputs: five irregular GHI lags + current four cloud values, plus
    deterministic Haurwitz clear-sky values at those historical timestamps.
    The latter are timestamp-derived, not new observed meteorology.
    """
    def __init__(self,in_dim=9,width=128,heads=8,patch=8,image_size=64,dropout=.1):
        super().__init__()
        if in_dim!=9:raise ValueError('Expected four cloud fractions followed by five GHI lags')
        self.normalizer=FeatureStandardizer(in_dim);self.clear_normalizer=FeatureStandardizer(5)
        self.width=width;self.patch=patch;self.npatch=(image_size//patch)**2
        # Ordering [t-60,t-30,t-20,t-10,t] preserves real lag spacing.
        self.register_buffer('lag_columns',torch.tensor([8,7,6,5,4],dtype=torch.long))
        self.register_buffer('lag_positions',torch.tensor([-6.,-3.,-2.,-1.,0.]))
        self.register_buffer('future_positions',torch.tensor([1.,2.,3.,6.]))
        self.hist_embed=nn.Linear(6,width)
        self.hist_blocks=nn.Sequential(HistoryBlock(width,heads,2,1,dropout),HistoryBlock(width,heads,2,2,dropout))
        self.patch_embed=nn.Conv2d(2,width,patch,stride=patch)
        self.spatial_pe=nn.Parameter(torch.zeros(1,self.npatch,width));nn.init.normal_(self.spatial_pe,std=.02)
        self.temporal_pe=nn.Parameter(torch.zeros(1,9,1,width));nn.init.normal_(self.temporal_pe,std=.02)
        block=nn.TransformerEncoderLayer(width,heads,4*width,dropout=dropout,activation='gelu',batch_first=True,norm_first=True)
        self.vit=nn.TransformerEncoder(block,2,enable_nested_tensor=False)
        self.cross_to_hist=CrossModalBlock(width,heads,dropout)
        self.cross_to_visual=CrossModalBlock(width,heads,dropout)
        self.start_embed=nn.Linear(1,width);self.future_token=nn.Parameter(torch.zeros(1,4,width))
        dec=nn.TransformerDecoderLayer(width,heads,4*width,dropout=dropout,activation='gelu',batch_first=True,norm_first=True)
        self.decoder=nn.TransformerDecoder(dec,2);self.output=nn.Linear(width,1)
    def forward(self,x,images,r=None,r_mu=0.,r_std=1.):
        # images is (B,9,2,64,64), already computed only from past raw frames.
        if x.shape[1]!=14:raise ValueError('TMMF expects 9 common features + 5 deterministic historical clear-GHI values')
        common=self.normalizer(x[:,:9]);clear=self.clear_normalizer(x[:,9:])
        ghi=common[:,self.lag_columns]
        hist=torch.cat([ghi[...,None],clear[...,None],common[:,:4,None].transpose(1,2).expand(-1,5,-1)],dim=-1)
        h=self.hist_blocks(self.hist_embed(hist)+positional_encoding(self.lag_positions,self.width,10)[None])
        b,w,c,H,W=images.shape
        if w!=9 or c!=2:raise ValueError('Expected nine 2-channel flow maps')
        tokens=self.patch_embed(images.reshape(b*w,c,H,W)).flatten(2).transpose(1,2)
        tokens=self.vit(tokens+self.spatial_pe)
        visual=(tokens.reshape(b,w,self.npatch,self.width)+self.temporal_pe).reshape(b,w*self.npatch,self.width)
        memory=torch.cat([self.cross_to_hist(h,visual),self.cross_to_visual(visual,h)],dim=1)
        start=self.start_embed(ghi[...,None])+positional_encoding(self.lag_positions,self.width,10)[None]
        future=self.future_token.expand(b,-1,-1)+positional_encoding(self.future_positions,self.width,10)[None]
        target=torch.cat([start,future],dim=1)
        mask=torch.triu(torch.ones(9,9,device=x.device,dtype=torch.bool),diagonal=1)
        decoded=self.decoder(target,memory,tgt_mask=mask)
        pred=self.output(decoded[:,-4:]).squeeze(-1)
        return {'prediction':pred,'raw':pred,'base':None}
