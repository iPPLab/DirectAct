"""Exact grouped-axis reduction used by the paper PaliGemma expert initializer."""
import numpy as np
import hashlib

PREFIX='PaliGemma/llm/layers/'

MAP={
 'attn/q_einsum_1/w':('attn/q_einsum/w',{2:1024}),
 'attn/kv_einsum_1/w':('attn/kv_einsum/w',{3:1024}),
 'attn/attn_vec_einsum_1/w':('attn/attn_vec_einsum/w',{3:1024}),
 'mlp_1/gating_einsum':('mlp/gating_einsum',{2:1024,3:4096}),
 'mlp_1/linear':('mlp/linear',{1:4096,2:1024}),
}

def sha(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()

def rms(a):return float(np.sqrt(np.square(a.astype(np.float64)).mean()))

def resize(a,axes):
 for axis,n in sorted(axes.items()):
  assert a.shape[axis]%n==0
  shape=list(a.shape);ratio=shape[axis]//n;shape[axis:axis+1]=[n,ratio]
  a=a.reshape(shape).mean(axis=axis+1,dtype=np.float32)
 return a
