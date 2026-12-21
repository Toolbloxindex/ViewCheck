"""Independent measurement reconstruction for the B-only six-view witness file."""
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
import numpy as np
from scipy import ndimage as ndi
from scipy.io import loadmat
from optical_b import holes

TEACH="0b7aa2a252ff63d07a9aa3d9f9af218a57f0da1f4bb8fb5e00e6c6595ce18472"
TEST="8a19e3ef853a96d21bdf411e4846012218a7258bc5260fc8cf5aa908f395f9bf"
SOD=410.66
SDD=553.74
DIST=SOD/(.2*SOD/SDD)
RADIUS=235.13
Q=16384


def source(path,sha):
    with Path(path).open("rb") as fd:
        assert hashlib.file_digest(fd,"sha256").hexdigest()==sha
    return ZipFile(path)


def measurement(data,rows):
    record=loadmat(BytesIO(data),simplify_cells=True,variable_names=["CtDataFull"])["CtDataFull"]
    spec=record["parameters"]
    assert spec["distanceSourceOrigin"]==SOD and spec["distanceSourceDetector"]==SDD
    assert spec["pixelSizePost"]==.2 and np.array_equal(spec["angles"],np.arange(721)/2)
    assert record["sinogram"].shape==(721,560)
    selected=record["sinogram"][rows]
    assert np.isfinite(selected).all()
    return selected


def chords(signal,rows):
    """Estimate disk center by tangent extrapolation, then solve ray-circle intersections."""
    occupied=signal>.20
    first=occupied.argmax(axis=1)
    last=559-occupied[:,::-1].argmax(axis=1)
    assert np.all((last-first>=450)&(last-first<=500))
    edge=[]
    for base,direction in ((first,1),(last,-1)):
        j=base[:,None]+direction*np.arange(6)
        square=np.take_along_axis(signal,j,axis=1)**2
        avg=square.mean(axis=1)
        dev=square-avg[:,None]
        intercept=(j.mean(axis=1)-279.5
                   -avg*((j*dev).sum(axis=1)/(dev*dev).sum(axis=1)))
        edge.append(intercept)
    mid=(edge[0]+edge[1])/2
    angles=np.deg2rad(rows*.5)
    u,v=np.cos(angles),np.sin(angles)
    transverse=np.column_stack([u,-v])
    along=np.column_stack([v,u])
    center=np.zeros(2)
    for _ in range(3):
        scale=1.-along@center/DIST
        observed=mid*(scale**2-(RADIUS/DIST)**2)/scale
        center=np.linalg.lstsq(transverse,observed,rcond=None)[0]
    cx=center[0]*u-center[1]*v
    cy=center[0]*v+center[1]*u
    t=np.arange(560)[None,:]-279.5
    impact2=(t*(1.-cy[:,None]/DIST)-cx[:,None])**2/(1.+(t/DIST)**2)
    return 2.*np.sqrt(np.maximum(0,RADIUS**2-impact2))


def solid_curve(archive):
    only="htc2022_teaching_data/htc2022_solid_disc_full.mat"
    rows=np.arange(720)
    raw=measurement(archive.read(only),rows)
    count=chords(raw,rows).ravel()
    group=np.rint(count/4).astype(int).clip(0,118)
    n=np.bincount(group,minlength=119)
    enough=n>=32

    def mean(x):
        return np.bincount(group,weights=x.ravel(),minlength=119)[enough]/n[enough]

    s,l=mean(raw),mean(count)
    assert np.all(np.diff(s)>0) and np.all(np.diff(l)>0)
    return s,l


def corrected(raw,rows,curve):
    solid=chords(raw,rows)
    guard=(solid>=175)&(solid<=240)
    s,l=curve
    gain=np.median(raw[guard]/np.interp(solid[guard],l,s))
    deficit=np.where(solid>40,solid-np.interp(raw/gain,s,l),0.)
    normalized=(deficit/512).reshape(len(rows),140,4).mean(axis=-1).astype(np.float32)
    y=np.rint(normalized.astype(float)*(512*4*Q)).astype(np.int64)
    line=np.rint(solid.reshape(len(rows),140,4).sum(axis=-1)-y/Q).astype(np.int64)
    return y,line


def read_all(teach_path,test_path):
    with source(teach_path,TEACH) as z:
        curve=solid_curve(z)
    records={}
    with source(test_path,TEST) as z:
        rows=np.arange(6)*60
        for level in range(1,8):
            stub=f"htc2022_0{level}b_"
            data=z.read(stub+"full.mat")
            raw=measurement(data,rows)
            y,m=corrected(raw,rows,curve)
            support=loadmat(BytesIO(z.read(stub+"recon_fbp_seg.mat")),simplify_cells=True,
                            mat_dtype=True,variable_names=["reconFullFbpSeg"])["reconFullFbpSeg"]
            assert support.dtype.kind=='b' and support.shape==(512,512)
            ct=ndi.binary_fill_holes(support)&~support
            with Image.open(BytesIO(z.read(stub+"photo.png"))) as image:
                assert image.size==(512,512)
                optical,meta=holes(np.asarray(image.convert("RGB")))
                assert not meta["flags"]
            records[level]=y,m,ct,optical
    return records
