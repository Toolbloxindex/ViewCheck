"""Check orientation against the teaching images and measured detector."""

from geometry import *
import json


def orientation(s):
    t = np.deg2rad(np.arange(0, 360, 3))
    v = s[::6].copy()
    f = np.fft.rfftfreq(1024)
    ramp = f * np.exp(-2.0 * f * f)
    z = np.fft.irfft(np.fft.rfft(v, n=1024, axis=1) * ramp, n=1024)[:, :560]
    x, y = np.meshgrid(np.arange(1.5, 512, 4) - 255.5, np.arange(1.5, 512, 4) - 255.5)
    rec = np.zeros_like(x)
    for a, r in zip(t, z, strict=True):
        u = (x * np.cos(a) - y * np.sin(a)) / (1 - (x * np.sin(a) + y * np.cos(a)) / L)
        rec += np.interp(u, TD, r, left=0, right=0)
    return rec


def run():
    curve = calibration()
    print("calibration", len(curve[0]), curve[0][[0, -1]], curve[1][[0, -1]])
    with teaching() as z:
        for name in ("solid_disc",) + TEACH:
            s = load(z, name)
            r = load(z, name, "label")
            core = ndi.binary_fill_holes(r)
            actual = np.argwhere(core)[:, ::-1].mean(axis=0) - 255.5
            gaps = []
            for theta in STARTS:
                rays, c = acquisition(s, theta, "sector", curve)
                a = np.deg2rad(theta)
                projected = (
                    np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ actual
                )
                gaps.append(float(np.linalg.norm(projected - c)))
            model = orientation(s)
            truth = r.reshape(128, 4, 128, 4).mean(axis=(1, 3))
            scores = [
                np.corrcoef(model.ravel(), np.rot90(w, k).ravel())[0, 1]
                for w in [truth, truth.T]
                for k in range(4)
            ]
            print(
                name,
                "xy",
                actual,
                "gaps",
                np.round(gaps, 2),
                "correlations",
                np.round(scores, 4),
            )
            if name != "solid_disc":
                assert np.argmax(scores) == 0 and scores[0] > 0.94
            assert max(gaps) < 2
    print("PASS independent FBP orientation")


if __name__ == "__main__":
    run()
