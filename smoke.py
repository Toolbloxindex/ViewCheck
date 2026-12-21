from model import *
from geometry import pathlength


def run():
    prepare()
    m = Meter(120)
    f = Fan(ORDER["spread"], "cuda")
    sx = f.support(torch.zeros(1, 2, device="cuda"))
    Y = f.project(sx)[0].cpu().numpy()
    analytic = pathlength([0, 0], f.degrees).reshape(35, 140, 4).mean(-1) / 512
    print("Forward solid mean absolute discrepancy", np.abs(analytic - Y).mean())
    assert np.abs(analytic - Y).mean() < 0.01
    rays, c, x = generate(f, 6)
    b = f.features(rays, c)
    print(
        "Synthetic",
        rays.shape,
        c.shape,
        x.shape,
        b.shape,
        b.min().item(),
        b.max().item(),
    )
    net = UNet().cuda()
    logits = net(b)
    loss = criterion(logits, x)
    loss.backward()
    print("loss", float(loss.detach()))
    assert np.isfinite(loss.detach().cpu().numpy()) and b.shape == (6, 12, 128, 128)
    print("SIRT", float(f.sirt(rays, c, 3).mean()))
    print("health", m.step("end"))


if __name__ == "__main__":
    run()
