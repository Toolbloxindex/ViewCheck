"""Reproduce the two measured uncertainty radii on B01 through B04 only."""
from check import np, math, Q, deposition, argparse, ndi
from source_data import TEACH,TEST,source,solid_curve,measurement,corrected,loadmat,BytesIO,Image,holes


def verify(teach,test):
    with source(teach,TEACH) as z:
        curve=solid_curve(z)
    masks=[]
    scans=[]
    with source(test,TEST) as z:
        for i in range(1,5):
            stub=f"htc2022_0{i}b_"
            plate=loadmat(BytesIO(z.read(stub+"recon_fbp_seg.mat")),simplify_cells=True,mat_dtype=True)["reconFullFbpSeg"]
            scans.append(z.read(stub+"full.mat"))
            with Image.open(BytesIO(z.read(stub+"photo.png"))) as image:
                photo=holes(np.asarray(image.convert("RGB")))[0]
            masks.extend([ndi.binary_fill_holes(plate)&~plate,photo])
    schedules=[(np.arange(n)*360//n,start) for n in (4,6,8,12) for start in (0,90,180,270)]
    seen={int(row) for offset,start in schedules for row in offset+start}
    projected={}
    for row in sorted(seen):
        b=np.zeros((8,140),np.int64)
        for group,a in deposition(row*.5):
            for i,mask in enumerate(masks):
                select=mask.ravel()
                np.add.at(b[i],group[select],a[select])
        projected[row]=b
    worst=np.zeros((2,2))
    for k,data in enumerate(scans):
        for offset,start in schedules:
            rows=offset+start
            raw=measurement(data,rows)
            y,m=corrected(raw,offset,curve)
            ref=np.stack([projected[int(row)][2*k:2*k+2] for row in rows],axis=1)
            r=(y-ref)/Q
            beta=np.clip((r*m).sum(axis=-1)/(m*m).sum(axis=-1),-.1,.1)
            residual=r-beta[...,None]*m
            for j,e in enumerate((r,residual)):
                worst[j]=np.maximum(worst[j],np.linalg.norm(e,axis=2).max(axis=1))
    print("Maximum gain residual CT, photo",worst[0].tolist())
    print("Maximum drift residual CT, photo",worst[1].tolist())
    thresholds=tuple(math.ceil(1.10*x) for x in (worst[0].max(),worst[1,0],worst[1].max()))
    print("Gain, drift CT, drift both",thresholds)
    assert thresholds==(441,197,317)
    print("PASS")


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teaching_zip")
    parser.add_argument("test_zip")
    args=parser.parse_args()
    verify(args.teaching_zip,args.test_zip)
