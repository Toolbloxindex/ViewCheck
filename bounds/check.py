"""Independent checker for six native fan-view local-area certificates.

No optimizer, external project imports or network. Call --source to tie the
derived measurements to the original B archives using an independent reader.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"

from pathlib import Path
from fractions import Fraction
from functools import lru_cache
import argparse
import hashlib
import json
import math
import numpy as np
from scipy import ndimage as ndi

ROOT=Path(__file__).parent
Q=16384
S=32768
DEN=10*Q*S
SHAPE=(6,140)
MAX_GAIN=441
N=512*512
ANGLES=(0,30,60,90,120,150)
Y,X=np.indices((512,512),dtype=np.float64)-255.5
INTERIOR=(X**2+Y**2<=210**2).ravel()


def integer_array(x,shape,bound):
    a=np.asarray(x)
    if a.shape!=shape or a.dtype.kind!='i' or a.min() < -bound or a.max()>bound:
        raise ValueError("Malformed integer data")
    return a.astype(np.int64)


def mask(runs):
    a=np.zeros(128**2,bool)
    end=0
    for i,n in runs:
        assert 0<=end<=i and n>0 and i+n<=len(a)
        a[i:i+n]=True
        end=i+n
    return np.kron(a.reshape(128,128),np.ones((4,4),bool))


def region(forecast,r):
    labs,count=ndi.label(forecast,np.ones((3,3),bool))
    assert count>0 and r in (0,8)
    sizes=np.bincount(labs.ravel())
    largest=labs==(1+sizes[1:].argmax())
    return largest if r==0 else ndi.distance_transform_edt(~largest)<=r


@lru_cache(maxsize=6)
def deposition(angle):
    """Build two native detector endpoints per cell, combining equal groups."""
    assert 0<=angle<360 and int(2*angle)==2*angle
    t=math.radians(angle)
    co,si=math.cos(t),math.sin(t)
    dist=553.74/.2
    lateral=(co*X-si*Y).ravel()
    depth=(si*X+co*Y).ravel()
    mag=1./(1.-depth/dist)
    pos=lateral*mag
    weight=mag*np.sqrt(1.+(pos/dist)**2)
    loc=pos+279.5
    i=np.floor(loc).astype(np.int32)
    # Right endpoint crosses the four-channel group only at offset three.
    f=(loc-i)*(i%4==3)
    endpoints=[]
    for group,part in ((i//4,1.-f),((i+1)//4,f)):
        a=np.rint(Q*weight*part).astype(np.int64)
        valid=(group>=0)&(group<140)&(a>0)
        endpoints.append((np.where(valid,group,0),np.where(valid,a,0)))
    assert np.max(endpoints[0][1]+endpoints[1][1])<=2*Q
    return endpoints


def project(holes):
    y=np.zeros(SHAPE,np.int64)
    inside=holes.ravel()
    for j,angle in enumerate(ANGLES):
        for group,a in deposition(angle):
            np.add.at(y[j],group[inside],a[inside])
    return y


def feasible(r,m,eps):
    """Existence of per-row additive e and beta, checked over exact rationals."""
    for q,t in zip(r,m):
        if sum(int(z)**2 for z in q)>(MAX_GAIN*Q)**2:
            return False
        norm=sum(int(z)**2 for z in t)
        cross=sum(int(z)*int(k) for z,k in zip(t,q))
        beta=Fraction(cross,Q*norm) if norm else Fraction(0)
        beta=min(Fraction(1,10),max(-Fraction(1,10),beta))
        v=[Fraction(int(x),Q)-beta*int(z) for x,z in zip(q,t)]
        if sum(x*x for x in v)>eps**2:
            return False
    return True


def support(v,eps):
    sq=sum(int(x)**2 for x in v)
    # Ceiling of norm times 10*Q*eps, with integer arithmetic.
    sq*=int(10*Q*eps)**2
    return math.isqrt(sq)+int(math.isqrt(sq)**2<sq)


def lower(record,y,m,roi,eps):
    v=integer_array(record["multipliers"],(2,6,140),8*S)
    field=np.zeros(N,np.int64)
    value=0
    for j,angle in enumerate(ANGLES):
        z=v[0,j]+v[1,j]
        value+=10*sum(int(p)*int(x) for p,x in zip(z,y[j]))
        value-=support(v[0,j],MAX_GAIN)+support(v[1,j],eps)
        value-=Q*abs(sum(int(k)*int(x) for k,x in zip(v[1,j],m[j])))
        for group,a in deposition(angle):
            field+=a*z[group]
    # At most 6*2*Q*16*S per entry and at most N entries in the sum.
    pen=np.maximum(field-(Q*S)*roi.ravel(),0)
    value-=10*int(pen.sum(dtype=np.int64))
    return max(0,value)


def individual(record,y,m,roi,eps):
    """Realize every saved feasible binary alternative and verify directly."""
    answers=record["answers"]
    assert len(answers)==6
    successes=0
    for j,answer in enumerate(answers):
        if answer is None:
            continue
        targets=integer_array(answer["prefix"],(140,),N)
        assert np.all(targets>=0)
        (u,a),(v,b)=deposition(ANGLES[j])
        # Pixels contributing to just one detector group, ordered by group
        # and raster index. Stable sorting makes the witness unambiguous.
        ok=INTERIOR & ~roi.ravel() & ((a>0)^(b>0))
        ids=np.flatnonzero(ok)
        group=np.where(a>0,u,v)
        ordered=ids[np.argsort(group[ids],kind="stable")]
        count=np.bincount(group[ids],minlength=140)
        assert np.all(targets<=count)
        begin=count.cumsum()-count
        keep=np.arange(len(ids))-begin[group[ordered]]<targets[group[ordered]]
        selected=ordered[keep]
        assert len(selected)==answer["pixels"] and np.all(ok[selected])
        measured=np.zeros(140,np.int64)
        np.add.at(measured,u[selected],a[selected])
        np.add.at(measured,v[selected],b[selected])
        r=y[j]-measured
        beta=int(answer["beta_milli"])
        assert abs(beta)<=100
        assert sum(int(x)**2 for x in r)<=(MAX_GAIN*Q)**2
        e=1000*r-beta*Q*m[j]
        assert sum(int(x)**2 for x in e)<=(1000*Q*eps)**2
        successes+=1
    return successes


def replay(source=None):
    records=json.loads((ROOT/"evidence.json").read_text())
    assert len(records)==7
    if source:
        from source_data import read_all
        replayed=read_all(*source)
    for i,rec in enumerate(records,1):
        assert rec["level"]==i
        y=integer_array(rec["observed"],SHAPE,10000*Q)
        m=integer_array(rec["direction"],SHAPE,10000)
        if source:
            yr,mr,ct,photo=replayed[i]
            assert np.array_equal(yr,y) and np.array_equal(mr,m)
            projections={"CT":project(ct),"photo":project(photo)}
        predicted={name:mask(rec[name]) for name in ("classic","calibrated","network")}
        for label,p in predicted.items():
            r=y-project(p)
            if source:
                assert [int(np.count_nonzero(p^ref)) for ref in (ct,photo)]==rec["proxy_errors"][label]
            for eps in (197,317):
                assert feasible(r,m,eps)==rec["fits"][label][str(eps)]
        if i==2:
            misses=json.loads((ROOT/"B02-misses.json").read_text())
            assert len(misses)==6
            assert {(w["name"],w["eps"]) for w in misses}=={
                (name,r) for name in predicted for r in (197,317)}
            assert rec["fits"]["network"]["197"] and rec["fits"]["network"]["317"]
            for w in misses:
                p=predicted[w["name"]]
                eps=w["eps"]
                bound=lower(w,y,m,~p,eps)
                assert bound==w["floor"]
                if rec["fits"][w["name"]][str(eps)]:
                    assert bound==0
                if source:
                    counts=[int((~p&ref).sum()) for ref in (ct,photo)]
                    assert counts==w["proxy_misses"] and min(counts)*DEN>=bound
                print(f"B02 {w['name']} eps={eps} miss_lower={bound/DEN:.4f}")
        assert len(rec["claims"])==4
        for claim,(radius,eps) in zip(rec["claims"],((0,197),(0,317),(8,197),(8,317))):
            assert claim["radius"]==radius and claim["eps"]==eps
            roi=region(predicted["classic"],radius)
            assert int(roi.sum())==claim["area"]
            val=lower(claim,y,m,roi,eps)
            assert val==claim["floor"]
            ns=individual(claim,y,m,roi,eps)
            assert ns==claim["binary_empty"]
            for name,p in predicted.items():
                assert int((p&roi).sum())==claim[name+"_area"]
            if source:
                for kind,ref in (("CT",ct),("photo",photo)):
                    area=int((roi&ref).sum())
                    ok=feasible(y-projections[kind],m,eps)
                    assert ok==claim[kind+"_valid"] and area==claim[kind+"_area"]
                    if ok: assert area*DEN >= val
            print(f"B{i:02d} r={radius} eps={eps} area={int(roi.sum())} lower={val/DEN:.4f}",
                  f"single_empty={ns}/6 CT={int(claim['CT_valid'])} photo={int(claim['photo_valid'])}")
    print("PASS 28 lower bounds and saved individual-view witnesses")
    if source:
        print("PASS source measurements, CT and optical comparisons")
    else:
        print("Source-independent replay only. CT and photo checks require --source.")


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",nargs=2,metavar=("TEACH_ZIP","TEST_ZIP"))
    replay(parser.parse_args().source)
