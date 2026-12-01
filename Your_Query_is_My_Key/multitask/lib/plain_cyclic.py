"""Plain norm-free cyclic attention: same forward as fused6, ordinary autograd.

No role balancing, PCGrad, custom backward, gradient rescaling, or UCRA_STATS.
"""
import torch
import torch.nn.functional as F
from fused6 import CyclicSelfAttention,apply_rope_single
class PlainCyclicSelfAttention(CyclicSelfAttention):
 def forward(self,x,is_causal=True):
  B,T,D=x.shape;H=self.n_heads;dh=self.d_head
  cos=self.cos_cached[:,:T].to(x.dtype);sin=self.sin_cached[:,:T].to(x.dtype)
  z=self.w_qk(x).view(B,T,H,dh);q=apply_rope_single(z,cos,sin);k=torch.roll(q,shifts=-1,dims=2)
  q=q.permute(0,2,1,3);k=k.permute(0,2,1,3);v=self.w_v(x).view(B,T,H,dh).permute(0,2,1,3)
  out=F.scaled_dot_product_attention(q,k,v,is_causal=is_causal).permute(0,2,1,3).reshape(B,T,D)
  return self.w_o(out)
