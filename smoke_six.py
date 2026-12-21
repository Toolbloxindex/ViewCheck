from learned import *
from physics import LinearFan, schedule
from model import prepare

prepare(725)
net = Update()
for i, n in enumerate([4, 6, 8, 12]):
    op = LinearFan(schedule(n), "cpu")
    y, c, x = synthetic(op, 2, i % 3)
    print(n, y.shape, x.float().mean().item())
    results = iterate(net, op, y, c)
    cost = combined_loss(results, x)
    cost.backward()
    for p in net.parameters():
        assert torch.isfinite(p.grad).all()
    print("loss", round(cost.item(), 5))
    net.zero_grad(set_to_none=True)
print("CPU gradients PASS")
