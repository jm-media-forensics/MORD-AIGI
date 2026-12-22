"""Fixed full-image framing, bilinear output side 256/384/512, same JPEG references."""
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path
from PIL import Image,JpegImagePlugin
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from make_encoded_sets import TEST,IMG_EXT
from followup_spec import V1,SYM,save_json

ROOT=Path('/mnt/data/reviewcode_data/r2_resolution_curve')


def convert(job):
    src,dst,ref,side=job
    with Image.open(src) as image:im=image.convert('RGB')
    if min(im.size)<256:
        w,h=im.size;tile=Image.new('RGB',(w*math.ceil(256/w),h*math.ceil(256/h)))
        for x in range(0,tile.width,w):
            for y in range(0,tile.height,h):tile.paste(im,(x,y))
        im=tile
    im=im.resize((side,side),Image.Resampling.BILINEAR)
    with Image.open(ref) as r:tables=r.quantization;sub=JpegImagePlugin.get_sampling(r)
    assert tables
    im.save(dst,'JPEG',qtables=tables,subsampling=sub if sub in (0,1,2) else 2,progressive=False,optimize=False)


def main():
    if (ROOT/'manifest.json').exists():return
    ROOT.mkdir(parents=True,exist_ok=True)
    pairing=json.loads((Path(V1)/'manifest.json').read_text())['pairing']
    direct=ROOT/'256'
    if not direct.exists():direct.symlink_to(Path(SYM)/'test',target_is_directory=True)
    for side in (384,512):
        jobs=[]
        for gen in sorted(Path(TEST).iterdir()):
            if not gen.is_dir():continue
            for cls in ('0_real','1_fake'):
                folder=ROOT/str(side)/gen.name/cls;folder.mkdir(parents=True,exist_ok=True)
                srcs=sorted(p for p in (gen/cls).iterdir() if p.suffix.lower() in IMG_EXT)[:800]
                for src in srcs:
                    name=src.stem+'.jpg'
                    ref=src if cls=='0_real' else Path(pairing[str(Path(V1)/'test'/gen.name/cls/name)])
                    jobs.append((str(src),str(folder/name),str(ref),side))
        assert len(jobs)==12800
        with Pool(4) as pool:pool.map(convert,jobs,chunksize=24)
        print('Prepared output side',side,len(jobs),flush=True)
    save_json(ROOT/'manifest.json',{'sides':[256,384,512],'images_per_side':12800,
        'protocol':'Identical full source framing, RGB/tile-if-small then bilinear stretch to the declared side, then the same V1 JPEG references.',
        'training':'Existing symmetric256 checkpoints frozen; no retraining or test-based selection.',
        'network_inputs':'BCPR/PiD/NPR/FreqNet retain each cached side; UnivFD keeps its original CLIP preprocessing.',
        'interpretation':'Test-resolution sensitivity and input-size distribution shift. This is not a training-resolution-matched comparison, and not a short-side/aspect-preserving resize curve.'})


if __name__=='__main__':main()
