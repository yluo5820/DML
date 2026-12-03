"""Independent float64 readout reconstruction for auditing, not model inference."""
import math
import numpy as np
from scipy.special import erf


def linear(x,state,key):
    out=np.asarray(x,dtype=np.float64)@np.asarray(state[key+'.weight'],dtype=np.float64).T
    if key+'.bias' in state:out=out+np.asarray(state[key+'.bias'],dtype=np.float64)
    return out


def norm(x,state,key):
    x=np.asarray(x,dtype=np.float64)
    return (x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-5)*np.asarray(state[key+'.weight'])+np.asarray(state[key+'.bias'])


def gelu(x):return .5*x*(1+erf(x/math.sqrt(2)))


def causal_head(state,features,prefix=''):
    x=linear(features,state,prefix+'projection')
    if x.ndim!=3 or x.shape[-1]!=256 or not np.isfinite(x).all():raise ValueError('Need finite [batch,time,1408] input')
    b,t,d=x.shape
    pos=np.arange(t,dtype=np.float32)[:,None]
    rates=np.exp(np.arange(0,256,2,dtype=np.float32)*np.float32(-math.log(10000.)/256))
    pe=np.empty((t,256),dtype=np.float32);pe[:,0::2]=np.sin(pos*rates);pe[:,1::2]=np.cos(pos*rates);x=x+pe
    for index in range(2):
        key=prefix+f'layers.{index}';y=norm(x,state,key+'.norm1')
        qkv=linear(y,state,key+'.self_attn.in_proj')
        q,k,v=[a.reshape(b,t,4,64).transpose(0,2,1,3) for a in np.split(qkv,3,axis=-1)]
        attention=np.einsum('bhid,bhjd->bhij',q,k)/8.
        attention=np.where(np.triu(np.ones((t,t),bool),1),-np.inf,attention)
        attention=np.exp(attention-attention.max(-1,keepdims=True));attention/=attention.sum(-1,keepdims=True)
        combined=np.einsum('bhij,bhjd->bhid',attention,v).transpose(0,2,1,3).reshape(b,t,256)
        x=x+linear(combined,state,key+'.self_attn.out_proj')
        y=norm(x,state,key+'.norm2');x=x+linear(gelu(linear(y,state,key+'.linear1')),state,key+'.linear2')
    return linear(x,state,prefix+'readout')[...,0]


def export_state(model_state):
    result={k:v.detach().cpu().numpy() for k,v in model_state.items()}
    # MultiheadAttention stores fused projection under in_proj_weight/bias;
    # expose conventional linear suffixes for the independent implementation.
    for key in list(result):
        if key.endswith('in_proj_weight'):result[key[:-7]+'.weight']=result.pop(key)
        elif key.endswith('in_proj_bias'):result[key[:-5]+'.bias']=result.pop(key)
    return result


def fierce_risk(state,predicted,remaining):
    adapter=linear(gelu(linear(norm(predicted,state,'shared_adapter.0'),state,'shared_adapter.1')),state,'shared_adapter.3')
    inputs=predicted+adapter+linear(np.asarray(remaining)[...,None],state,'budget_embedding')
    return causal_head(state,inputs,'risk.')
