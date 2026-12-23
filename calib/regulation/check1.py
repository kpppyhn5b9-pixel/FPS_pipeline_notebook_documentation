import sys, json, numpy as np
import os; sys.path.insert(0, os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import utils
N=100; phi=(1+5**0.5)/2; r=1.618
# (a) carte dorée seule, depuis f0 uniforme = 1.0 : f[n+1] = 0.5*f0 + 0.5*r*f[n]
f=np.ones(N)
for n in range(N-1): f[n+1]=0.5*1.0+0.5*r*f[n]
print("(a) cascade seule, f0=1 : std=%.3f  plateau=%.3f  phi^2=%.3f  f[0:7]=%s"%(f.std(), f[-1], phi**2, np.round(f[:7],3)))
print("    nb strates sous 2.0 :", int((f<2.0).sum()), " sous 0.9*plateau:", int((f<0.9*f[-1]).sum()))
# (b) C(t) des seules signatures pentagonales
sig=2*np.pi*(np.arange(N)%5)/5
d=np.diff(sig); d=((d+np.pi)%(2*np.pi))-np.pi
print("(b) C des signatures seules = %.4f  (cos 72deg = %.4f)"%(np.cos(d).mean(), np.cos(2*np.pi/5)))
# poids spirale
W=np.array(utils.generate_spiral_weights(N,c=0.1,closed=False,mirror=False))
print("W[0] nonzero:", np.nonzero(W[0])[0], W[0][np.nonzero(W[0])[0]], " W[99] nonzero:", np.nonzero(W[99])[0], " sommes de lignes non nulles:", np.nonzero(np.abs(W.sum(1))>1e-12)[0])
