import numpy as np, glob, os
d="logits/table5_pool_mild_all"
def L(t):
    z=np.load(f"{d}/{t}.npz", allow_pickle=True); return z
ref=L("npr_s100"); lab=ref["labels"]; paths=list(ref["paths"])
def lg(t):
    z=L(t); assert list(z["paths"])==paths; return z["logits_clean"][:,0]
acc=lambda x:((x>0)==lab).mean()*100
for s in (1,2,3):
    b,p=lg(f"bcpr_s{s}"),lg(f"pid_s{s}")
    print("seed",s,"BCPR %.2f PiD %.2f MORD %.2f"%(acc(b),acc(p),acc(b+p)))
for t in ("npr_s100","npr_s2","npr_s3"): print(t,"%.2f"%acc(lg(t)))
f=np.load("logits/r2_factor_raw/r2_fact_raw_clean_bcpr_s1.npz",allow_pickle=True)
k=lambda ps:sorted("/".join(str(x).split("/")[-3:]) for x in ps)
print("same pool as factorial:", k(f["paths"])==k(paths))
