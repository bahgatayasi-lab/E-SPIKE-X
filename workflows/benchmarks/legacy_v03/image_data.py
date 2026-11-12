"""Lazy image windows: store each resized frame once, not once per sample/window."""
from __future__ import annotations
import numpy as np
import torch
from torch.utils.data import Dataset

class WindowDataset(Dataset):
    def __init__(self,data,indices,y_mean,y_std,representation='events',theta=.08):
        self.data=data;self.ids=np.asarray(indices);self.ym=y_mean;self.ys=y_std
        self.representation=representation;self.theta=theta
        if representation not in ['events','differences','rgb']:raise ValueError('Unknown representation')
        if representation=='rgb' and 'frames_rgb' not in data:raise ValueError('RGB cache absent')
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        j=self.ids[i];ix=self.data['window_indices'][j]
        if self.representation=='rgb':
            img=self.data['frames_rgb'][ix[1:]].astype(np.float32)/255.
        else:
            f=self.data['frames_gray'][ix].astype(np.float32)/255.
            diff=np.diff(f,axis=0)
            if self.representation=='events':img=np.stack([diff>self.theta,diff < -self.theta],axis=1).astype(np.float32)
            else:img=np.stack([np.maximum(diff,0),np.maximum(-diff,0)],axis=1)
        return (torch.from_numpy(self.data['X'][j].astype(np.float32)),
                torch.from_numpy(((self.data['Y'][j]-self.ym)/self.ys).astype(np.float32)),
                torch.tensor(self.data['R'][j],dtype=torch.float32),torch.from_numpy(img))
