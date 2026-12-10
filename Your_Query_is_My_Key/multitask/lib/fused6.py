"""DEPRECATED / UNUSED (audit L3): no experiment in this repo imports this module.
It implements a PCGrad-style gradient-surgery + activation-balancing VARIANT of
cyclic attention that is NOT part of any published result. Kept only for
historical reference -- do not use it to reproduce anything.
"""
"""Computational transcription of user's fused6. Statistics logging retained."""
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
 from ucra_model import UCRA_STATS
except ImportError:
 UCRA_STATS={'nQ':None,'nK':None,'cos':None,'n':0}
def apply_rope_single(z,cos,sin):
 half=z.size(-1)//2;z1,z2=z[...,:half],z[...,half:]
 return torch.cat([z1*cos-z2*sin,z1*sin+z2*cos],dim=-1)
class _FusedCyclicActBalWPCGradRoll(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,w_qk,cos,sin,n_heads,use_w_pcgrad=True,use_act_balance=True):
  B,T,D=x.shape;H=n_heads;d_h=D//H
  z_raw=F.linear(x,w_qk).view(B,T,H,d_h);q=apply_rope_single(z_raw,cos,sin);k=torch.roll(q,shifts=-1,dims=2)
  ctx.n_heads=H;ctx.use_w_pcgrad=use_w_pcgrad;ctx.use_act_balance=use_act_balance;ctx.save_for_backward(x.detach(),w_qk.detach(),cos,sin)
  return q,k
 @staticmethod
 def backward(ctx,g_q,g_k_rolled):
  x,w_qk,cos,sin=ctx.saved_tensors;H=ctx.n_heads;g_k=torch.roll(g_k_rolled,shifts=1,dims=2);orig_dtype=g_q.dtype;gq=g_q.float();gk=g_k.float();cosf,sinf=cos.float(),sin.float();B,T,_,d_h=gq.shape;D=H*d_h;M=d_h//2;N=B*T;eps=1e-8
  gq0,gq1=gq[...,:M],gq[...,M:];gq_raw=torch.cat([gq0*cosf+gq1*sinf,-gq0*sinf+gq1*cosf],dim=-1)
  gk0,gk1=gk[...,:M],gk[...,M:];gk_raw=torch.cat([gk0*cosf+gk1*sinf,-gk0*sinf+gk1*cosf],dim=-1)
  xf=x.reshape(N,D).float();gW_Q_raw=(gq_raw.reshape(N,D).t()@xf).view(H,d_h,D);gW_K_raw=(gk_raw.reshape(N,D).t()@xf).view(H,d_h,D)
  w_nq_raw=torch.sqrt(gW_Q_raw.square().sum(dim=(1,2),keepdim=True)+1e-16);w_nk_raw=torch.sqrt(gW_K_raw.square().sum(dim=(1,2),keepdim=True)+1e-16);w_dot_raw=(gW_Q_raw*gW_K_raw).sum(dim=(1,2),keepdim=True);w_cos_raw=w_dot_raw/(w_nq_raw*w_nk_raw+1e-12)
  nQ_list=[float(v) for v in w_nq_raw.view(-1)];nK_list=[float(v) for v in w_nk_raw.view(-1)];cs_list=[float(v) for v in w_cos_raw.view(-1)]
  if UCRA_STATS['nQ'] is None:UCRA_STATS.update(nQ=nQ_list,nK=nK_list,cos=cs_list,n=1)
  else:
   UCRA_STATS['nQ']=[o+v for o,v in zip(UCRA_STATS['nQ'],nQ_list)];UCRA_STATS['nK']=[o+v for o,v in zip(UCRA_STATS['nK'],nK_list)];UCRA_STATS['cos']=[o+v for o,v in zip(UCRA_STATS['cos'],cs_list)];UCRA_STATS['n']+=1
  nq_sq=gq_raw.square().sum(dim=(0,1,3),keepdim=True);nk_sq=gk_raw.square().sum(dim=(0,1,3),keepdim=True);dot_act=(gq_raw*gk_raw).sum(dim=(0,1,3),keepdim=True);neg_dot_act=torch.clamp(dot_act,max=0.0)
  c_q=neg_dot_act/(nk_sq+eps);c_k=neg_dot_act/(nq_sq+eps);gq_p=gq_raw-c_q*gk_raw;gk_p=gk_raw-c_k*gq_raw
  if ctx.use_act_balance:
   nq_act=torch.sqrt(nq_sq+1e-16);nk_act=torch.sqrt(nk_sq+1e-16);active=((nq_act>eps)&(nk_act>eps)).float();nq_p=torch.sqrt(gq_p.square().sum(dim=(0,1,3),keepdim=True)+1e-16)+eps;nk_p=torch.sqrt(gk_p.square().sum(dim=(0,1,3),keepdim=True)+1e-16)+eps;mean_act_norm=.5*(nq_act+nk_act);s_q=torch.where(active>.5,mean_act_norm/nq_p,torch.ones_like(nq_p));s_k=torch.where(active>.5,mean_act_norm/nk_p,torch.ones_like(nk_p))
  else:s_q=torch.ones_like(nq_sq);s_k=torch.ones_like(nk_sq)
  gq_bal=gq_p*s_q;gk_bal=gk_p*s_k
  gW_Q_act=s_q.view(H,1,1)*(gW_Q_raw-c_q.view(H,1,1)*gW_K_raw);gW_K_act=s_k.view(H,1,1)*(gW_K_raw-c_k.view(H,1,1)*gW_Q_raw)
  if ctx.use_w_pcgrad:
   w_nq_act_sq=gW_Q_act.square().sum(dim=(1,2),keepdim=True);w_nk_act_sq=gW_K_act.square().sum(dim=(1,2),keepdim=True);w_dot_act=(gW_Q_act*gW_K_act).sum(dim=(1,2),keepdim=True);w_neg_dot=torch.clamp(w_dot_act,max=0.)
   gW_Q_wp=gW_Q_act-(w_neg_dot/(w_nk_act_sq+eps))*gW_K_act;gW_K_wp=gW_K_act-(w_neg_dot/(w_nq_act_sq+eps))*gW_Q_act
   w_nq_act=torch.sqrt(w_nq_act_sq+1e-16);w_nk_act=torch.sqrt(w_nk_act_sq+1e-16);w_nq_wp=torch.sqrt(gW_Q_wp.square().sum(dim=(1,2),keepdim=True)+1e-16)+eps;w_nk_wp=torch.sqrt(gW_K_wp.square().sum(dim=(1,2),keepdim=True)+1e-16)+eps
   gW_Q_final=gW_Q_wp*(w_nq_act/w_nq_wp);gW_K_final=gW_K_wp*(w_nk_act/w_nk_wp)
  else:gW_Q_final=gW_Q_act;gW_K_final=gW_K_act
  grad_w_qk=(gW_Q_final+gW_K_final).view(D,D).to(orig_dtype);grad_x=(gq_bal+gk_bal).reshape(B,T,D).to(orig_dtype)@w_qk.to(orig_dtype)
  return grad_x,grad_w_qk,None,None,None,None,None
class CyclicSelfAttention(nn.Module):
 def __init__(self,d_model,n_heads,max_len=2048,rope_base=10000.,use_w_pcgrad=True,use_act_balance=True):
  super().__init__();assert d_model%n_heads==0;self.d_model=d_model;self.n_heads=n_heads;self.d_head=d_model//n_heads;self.use_w_pcgrad=use_w_pcgrad;self.use_act_balance=use_act_balance;assert self.d_head%2==0
  self.w_qk=nn.Linear(d_model,d_model,bias=False);self.w_v=nn.Linear(d_model,d_model,bias=False);self.w_o=nn.Linear(d_model,d_model,bias=False)
  nn.init.normal_(self.w_qk.weight,mean=0.,std=.02);nn.init.normal_(self.w_v.weight,mean=0.,std=.02);nn.init.normal_(self.w_o.weight,mean=0.,std=.02)
  inv_freq=rope_base**(-2.*torch.arange(self.d_head//2,dtype=torch.float32)/self.d_head);t=torch.arange(max_len,dtype=torch.float32);freqs=torch.outer(t,inv_freq);self.register_buffer('cos_cached',freqs.cos().view(1,max_len,1,self.d_head//2),persistent=False);self.register_buffer('sin_cached',freqs.sin().view(1,max_len,1,self.d_head//2),persistent=False)
 def qk_parameters(self):return self.w_qk.weight.numel()
 def forward(self,x,is_causal=True):
  B,T,D=x.shape;H,d_h=self.n_heads,self.d_head;cos=self.cos_cached[:,:T].to(x.dtype);sin=self.sin_cached[:,:T].to(x.dtype)
  if self.training and (x.requires_grad or self.w_qk.weight.requires_grad):q,k=_FusedCyclicActBalWPCGradRoll.apply(x,self.w_qk.weight,cos,sin,H,self.use_w_pcgrad,self.use_act_balance)
  else:
   z_raw=self.w_qk(x).view(B,T,H,d_h);q=apply_rope_single(z_raw,cos,sin);k=torch.roll(q,shifts=-1,dims=2)
  q=q.permute(0,2,1,3);k=k.permute(0,2,1,3);v=self.w_v(x).view(B,T,H,d_h).permute(0,2,1,3);out=F.scaled_dot_product_attention(q,k,v,is_causal=is_causal);out=out.permute(0,2,1,3).reshape(B,T,D);return self.w_o(out)
