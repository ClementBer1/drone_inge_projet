"""Tests du modèle de liaison radio :  python3 test_link_model.py"""

from drone_basics.comm.link_model import Link, distance_m, gps_to_xy, xy_to_gps


def test_portee_et_pertes():
    link = Link(range_m=300, base_loss=0.0, seed=1)
    assert link.loss_probability(0) == 0.0
    assert link.loss_probability(150) < 0.1          # à mi-portée : ~6 %
    assert link.loss_probability(300) == 1.0         # hors de portée
    assert link.loss_probability(None) == 1.0        # position inconnue
    arrives = sum(link.send(i * 10.0, 100, 290) is not None for i in range(1000))
    assert arrives < 250                              # près du bord : beaucoup de pertes


def test_debit_et_saturation():
    link = Link(rate_bytes=10000, max_backlog=2.0, latency=0.0, jitter=0.0, base_loss=0.0)
    t = link.send(0.0, 10000, 0)                       # 1 s d'envoi
    assert abs(t - 1.0) < 1e-9
    assert abs(link.send(0.0, 10000, 0) - 2.0) < 1e-9  # attend la fin du premier
    assert abs(link.send(0.0, 10000, 0) - 3.0) < 1e-9
    assert link.send(0.0, 100, 0) is None              # file > 2 s : abandonné
    assert link.send(0.0, 100, 0, essential=True) is not None   # sauf l'essentiel
    assert link.stats(0.0)['satures'] == 1


def test_gps():
    lat0, lon0 = 37.41, -121.99
    lat, lon = xy_to_gps(30.0, -40.0, lat0, lon0)
    x, y = gps_to_xy(lat, lon, lat0, lon0)
    assert abs(x - 30.0) < 0.01 and abs(y + 40.0) < 0.01
    assert abs(distance_m(lat0, lon0, lat, lon) - 50.0) < 0.05


if __name__ == '__main__':
    test_portee_et_pertes()
    test_debit_et_saturation()
    test_gps()
    print('Modèle radio : tous les tests passent')
