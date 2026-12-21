"""Fixed native fan-view comparator for a nominal centered disk.

Assumptions and proof live in FAN-GAPS.md. All angles here are in degrees.
Offsets are from the start of the existing positive-sense wedge.
No measured images or sinograms are opened.
"""
from csv import DictWriter
from math import atan, ceil, cos, degrees, radians, sin
from sys import stdout

R = 35.0 / 410.66
WIDTHS = (90, 80, 70, 60, 50, 40, 30)
BUDGETS = (1, 2, 3, 4)


def direct(d):
    t = radians(d / 2)
    return d + 2 * degrees(atan(R * sin(t) / (1 - R * cos(t))))


def wrap(d):
    t = radians(d / 2)
    return d + 2 * degrees(atan(R * cos(t) / (1 + R * sin(t))))


def place(width, budget, last):
    """Integer half-degree gaps. Spread all spare half steps as evenly as possible."""
    start = 2 * width
    length = 360 - start - last
    return tuple((start + (length * i + budget // 2) // budget) / 2
                 for i in range(1, budget + 1))


def schedule(width, budget):
    if width not in WIDTHS or budget not in BUDGETS:
        raise ValueError("Outside the verified set")
    def options():
        for last in range(1, 360 - 2 * width - budget + 1):
            d = ceil((360 - 2 * width - last) / budget) / 2
            yield max(direct(d), wrap(last / 2)), last
    value, last = min(options())
    return value, place(width, budget, last)


def continuous(width, budget):
    if width not in WIDTHS or budget not in BUDGETS:
        raise ValueError("Outside the verified set")
    length = 180 - width
    low, high = 0.0, float(length)
    for _ in range(64):
        w = (low + high) / 2
        if wrap(w) < direct((length - w) / budget):
            low = w
        else:
            high = w
    d = (length - (low + high) / 2) / budget
    return direct(d), tuple(width + i * d for i in range(1, budget + 1))


def equal(width, budget):
    rows = tuple(width + ((360 - 2 * width) * i + (budget + 1) // 2)
                 // (budget + 1) / 2 for i in range(1, budget + 1))
    value = max(wrap(180 - rows[-1]),
                direct(max(x - y for x, y in zip(rows, (width,) + rows))))
    return value, rows


def csv_rows():
    for width in WIDTHS:
        for k in BUDGETS:
            value, rows = schedule(width, k)
            standard, baseline = equal(width, k)
            ideal, free = continuous(width, k)
            yield dict(wedge_deg=width, extra=k,
                       native_offsets_deg=" ".join(map(str, rows)),
                       max_gap_deg=f"{value:.8f}",
                       uniform_offsets_deg=" ".join(map(str, baseline)),
                       uniform_max_gap_deg=f"{standard:.8f}",
                       continuous_offsets_deg=" ".join(f"{x:.8f}" for x in free),
                       continuous_max_gap_deg=f"{ideal:.8f}")


if __name__ == "__main__":
    rows = list(csv_rows())
    writer = DictWriter(stdout, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
