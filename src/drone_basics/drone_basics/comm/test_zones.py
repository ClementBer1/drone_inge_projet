"""Tests du découpage de zone :  python3 test_zones.py"""

from drone_basics.comm.zones import split_zone


def area(r):
    return (r[1] - r[0]) * (r[3] - r[2])


def overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[2], b[2]))


def test_trois_drones():
    rect = (0.0, 90.0, 0.0, 40.0)                       # plus large que haute : bandes en x
    drones = [(80.0, 0.0), (5.0, 0.0), (40.0, 0.0)]
    parts = split_zone(rect, drones)
    assert parts[1] == (0.0, 30.0, 0.0, 40.0)           # le plus à l'ouest : bande ouest
    assert parts[2] == (30.0, 60.0, 0.0, 40.0)
    assert parts[0] == (60.0, 90.0, 0.0, 40.0)
    assert abs(sum(area(p) for p in parts) - area(rect)) < 1e-9
    assert all(overlap(a, b) == 0 for i, a in enumerate(parts) for b in parts[i + 1:])


def test_zone_haute_et_inconnu():
    parts = split_zone((0, 20, -50, 50), [(0, 40), None])   # plus haute : bandes en y
    assert parts[0] == (0, 20, 0.0, 50.0) and parts[1] == (0, 20, -50.0, 0.0)
    assert split_zone((0, 1, 0, 1), []) == []


if __name__ == '__main__':
    test_trois_drones()
    test_zone_haute_et_inconnu()
    print('Découpage de zone : tous les tests passent')
