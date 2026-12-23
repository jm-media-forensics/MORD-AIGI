import os,sys,numpy as np
T=os.path.expanduser("~/workspace/NPR-DeepfakeDetection-main2/datasets/WildRF/test")
OLD={".jpg",".jpeg",".png",".webp",".bmp"}; NEW=OLD|{".jfif"}
def lst(plat,ext):
    out=[]
    for c in ("0_real","1_fake"):
        d=os.path.join(T,plat,c); out+=[os.path.join(c,f) for f in sorted(os.listdir(d)) if os.path.splitext(f)[1].lower() in ext]
    return out
for s,ep in ((1,52),(2,81),(3,94)):
    o=np.load(os.path.expanduser(f"~/reviewcode/results/ufd_ci/wildrf_resize_lr4e4_s{s}_wildrf.npz")); n=np.load(f"results/wildrf_full_s{s}_wildrf.npz")
    for P,p in (("Facebook","facebook"),("Reddit","reddit"),("Twitter","twitter")):
        lo,ln=lst(p,OLD),lst(p,NEW); idx=[ln.index(x) for x in lo]
        assert len(o[P+"__y"])==len(lo) and len(n[P+"__y"])==len(ln)
        d=max(np.abs(o[P+"__"+k]-n[P+"__"+k][idx]).max() for k in ("lb","lp")); yy=(o[P+"__y"]==n[P+"__y"][idx]).all()
        print(s,P,len(lo),len(ln),"max|dlogit|=%.2e"%d,"labels_equal",yy)
