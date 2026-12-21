"""Independent negative controls. Neither check requires a camera file or optimizer."""
from check import ROOT, integer_array, SHAPE, Q, DEN, mask, lower, feasible, region, individual, project, json


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Enable assertions")
    b=json.loads((ROOT/"evidence.json").read_text())[1]
    y=integer_array(b["observed"],SHAPE,10000*Q)
    m=integer_array(b["direction"],SHAPE,10000)
    roi=region(mask(b["classic"]),0)
    w=b["claims"][0]
    val=lower(w,y,m,roi,197)
    assert val==4213115592211 and val>784*DEN and val<785*DEN
    assert individual(w,y,m,roi,197)==6
    assert feasible(y-project(mask(b["network"])),m,197)
    # Removing a valid dual's signal invalidates the claimed positive lower bound.
    w["multipliers"]=[[[0]*140 for j in range(6)] for i in range(2)]
    assert lower(w,y,m,roi,197)==0
    # Substituting an empty mask for a single-row alternative must fail.
    w["answers"][0]["prefix"]=[0]*140
    w["answers"][0]["pixels"]=0
    try:
        individual(w,y,m,roi,197)
    except AssertionError:
        pass
    else:
        raise AssertionError("Corruption accepted")
    print("PASS B02 binary feasibility, zero multiplier, impossible empty-control substitution")
