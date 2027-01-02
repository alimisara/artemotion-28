"""Small numerical check for the source likelihood; does not access labels."""
import numpy as np
import pandas as pd
from scipy.stats import binom
from conditional_mixture import source_likelihood
p=np.array([[.2,.7],[.8,.3]])
langs=pd.Index(['a','b'])
ns=np.array([5,10])
dist=np.array([[.8,.2],[.4,.6]])
src=pd.DataFrame({'source_language':['a','a','b','b'],'source_p_positive':[.4,.3,1.,.1234]})
ll,none=source_likelihood(p,src,langs,ns,dist)
assert none==1
np.testing.assert_allclose(np.exp(ll[0]),.8*binom.pmf(2,5,p[:,0])+.2*binom.pmf(4,10,p[:,0]))
np.testing.assert_allclose(np.exp(ll[1]),.2*binom.pmf(3,10,p[:,0]))
np.testing.assert_allclose(np.exp(ll[2]),.4*p[:,1]**5+.6*p[:,1]**10)
np.testing.assert_allclose(np.exp(ll[3]),p[:,1]**(.1234*5)*(1-p[:,1])**((1-.1234)*5))
print('Four source likelihood cases passed.')
