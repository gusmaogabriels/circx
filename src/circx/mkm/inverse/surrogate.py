import jax.numpy as jnp
from jax import jit, vmap
from jax.nn import relu, sigmoid

sm_act_funs = [relu]*10


@jit
def sm_state(params, x, theta, M):
    theta = (theta)*8.316455e-3*1e-3
    w_ = (M[:,:]!=0)*jnp.sign(M[:,:])
    MM = ((M<0)*1)*x.reshape(-1,1)-((M>=0)*1)
    MM_ = ((M>0)*1)*x.reshape(-1,1)-((M<=0)*1)
    eps = 1e-12
    activations = jnp.log((x)+eps)#*fac
    activations_ = jnp.log((x)+eps)
    #     for i, (w,w0) in enumerate(params):
    #         outputs = jnp.dot(jnp.exp(-w**2*1e6/theta+w0), activations)
    #         activations = sm_act_funs[i](outputs)

    for i,(wf, weq, b, c) in enumerate(params[0][:-1]):
    #for i,((w, b),) in enumerate(params[0][:-1]):
        #rvec = jnp.exp(jnp.dot((relu(w)+eps-1)*(-w_*(w_<0)).T,activations))
        #activations = jnp.dot((relu(w)+eps-1)*w_.T, activations)+(-b/theta+c)
#         rvec = jnp.exp(jnp.dot((relu(w)+eps-1)*(-w_*(w_<0)).T,activations)+(-b/theta))
#         rfor = jnp.exp(jnp.dot((relu(w)+eps-1)*(w_*(w_>0)).T,activations)+(-c/theta))
#         rvec = jnp.exp(jnp.dot((jnp.exp(wf))*(-w_*(w_<0)).T,activations))
#         req = jnp.exp(jnp.dot((jnp.exp(weq))*(w_).T,activations)+(-b/theta+c))
        rvec = jnp.exp(jnp.dot((relu(wf))*(-w_*(w_<0)).T,activations))
        req = jnp.exp(jnp.dot((relu(weq))*(w_).T,activations)+(-b/theta+c))
        #outputs_r = jnp.exp(activations)
        #activations = jnp.log(relu(jnp.dot(w2,outputs_r))+eps)
        #activations = jnp.dot(relu(w2),outputs_r)

    final_w, final_weq, final_b, final_c = params[0][-1]
#     #y = (jnp.dot(final_w, activations) + final_b)
#     #y = jnp.dot(relu(final_w), jnp.exp(activations))
#     y = jnp.exp(activations)

#     for i, (w, b, c) in enumerate(params[1][:-1]):
#         activations_ = jnp.dot(w, activations_)+(-b/theta+c)
#         #outputs_r = jnp.exp(activations_)
#         #activations_ = jnp.log(relu(jnp.dot(w2,outputs_r))+eps)
#         #activations_ = jnp.dot(relu(w2),outputs_r)

    for i,((w, b, c), w2) in enumerate(params[1][:-1]):
        activations_ = jnp.dot(w, activations_)+(-b/theta+c)
        outputs_r = jnp.exp(activations_)
        activations_ = jnp.log(1+jnp.dot(relu(w2),outputs_r))

    final_w_, final_b_, final_c_ = params[1][-1][0]
    y_ = jnp.dot(final_w_, activations_)+(-final_b_/theta+final_c_)

    #     den = (1.+jnp.sum(jnp.exp(y_)))**(final_b_+final_c_)
    #     num = (1-jnp.exp(y))
    #rvec = rvec*(jnp.product(MM,where=MM>=0,axis=0)*jnp.any(MM>=0,axis=0))[-len(y):]
    #y    = y*jnp.nan_to_num((jnp.product(MM_,where=MM_>=0,axis=0)*jnp.any(MM_>=0,axis=0))[-len(y):]/(jnp.product(MM,where=MM>=0,axis=0)*jnp.any(MM>=0,axis=0))[-len(y):],nan=0)
    #num = (1.-y)
    #num = (jnp.product(MM,where=MM>=0,axis=0)*jnp.any(MM>=0,axis=0))[-len(y):]*rvec-(jnp.product(MM_,where=MM_>=0,axis=0)*jnp.any(MM_>=0,axis=0))[-len(y):]*rfor
    num = rvec*(1.-req)
    #den = (1.+jnp.sum(y_))**(final_b_)
    den = jnp.exp(y_)
    kreac = jnp.exp(-final_b/theta+final_c)
    yy =  kreac*(num/den)#*rvec#((activations).sum(axis=1))*(jnp.product(MM,where=MM>=0,axis=0)*jnp.any(MM>=0,axis=0))[-len(activations):]
    return yy


# Make a batched version of the `state` function
batched_sm = vmap(sm_state, in_axes=(None,0,None,None))#, in_axes=(None, 0)))


@jit
def sm_state_ssitka(params, x, x_, theta, M):
    #print(x.shape)
    theta = (theta)*8.316455e-3*1e-3
    w_ = (M[:,:]!=0)*jnp.sign(M[:,:])
    eps = 1e-18
    activations = jnp.log(x+eps)
    activations_ = jnp.log(x_+eps)

    for i,(wf, wr, b, c) in enumerate(params[0][:-1]):
        rfwd = jnp.exp(jnp.dot((jnp.exp(wf))*(-w_*(w_<0)).T,activations))
        rrev = jnp.exp(jnp.dot((jnp.exp(wr))*(w_*(w_>0)).T,activations)+(-b/theta+c))

    final_w, final_weq, final_b, final_c = params[0][-1]

    kf = jnp.exp(-final_b/theta+final_c)
    rfwd = rfwd*kf

    for i,((w, b, c), w2) in enumerate(params[1][:-1]):
        activations_ = jnp.dot(w+1., activations_)+(-b/theta+c)
        outputs_r = jnp.exp(activations_)
        activations_ = jnp.log(1+jnp.dot(sigmoid(w2),outputs_r))

    final_w_ = params[1][-1][0]
    y_ = jnp.dot(jnp.exp(final_w_), activations_)

    num = rfwd-rrev#rvec*(1.-req)
    den = jnp.exp(y_)
    yy = (num/den)
    return yy


# Make a batched version of the `state` function
batched_sm_ssitka = vmap(sm_state_ssitka, in_axes=(None,0,None,None))#, in_axes=(None, 0)))
