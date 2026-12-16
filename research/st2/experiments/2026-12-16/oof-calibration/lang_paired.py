from dot_cv import *
from lang_effect import path
gold=votes('val').rename(columns={'language':'target_language','p_positive':'y'})
v=pd.read_csv('adaptive_run/ST2_Adaptive.zip').rename(columns={'p_positive':'base'}).merge(pd.read_csv(path),validate='one_to_one').merge(gold,validate='many_to_one')
def term(q):
    q=q.clip(.01,.99)
    return -v.y*np.log2(q)-(1-v.y)*np.log2(1-q)
pairs=['target_language','source_language']
w=1/v.groupby(pairs).painting.transform('size')/v.groupby('target_language').source_language.transform('nunique')/v.target_language.nunique()
d=term(v.p_positive)-term(v.base)
print('delta',w@d,'improved',((d*w).groupby(v.target_language).sum()<0).sum())
a=pd.DataFrame({'delta':w*d,'weight':w}).groupby(v.painting).sum()
rng=np.random.default_rng(1216)
b=rng.multinomial(len(a),np.ones(len(a))/len(a),20000)
print('fixed-weight paired interval',np.quantile((b@a.delta.values)/(b@a.weight.values),[.025,.975]))
