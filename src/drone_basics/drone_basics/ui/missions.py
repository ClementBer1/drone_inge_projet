"""Les missions proposées par les postes de pilotage (drone seul ou flotte)."""


# (clé, titre, réglages) ; réglage = (nom, libellé, type, défaut, options)
MISSIONS = [
    ('goto', 'Aller à un point', [
        ('x', 'x Est (m) — clic sur la carte', 'float', 10.0, (-200, 200)),
        ('y', 'y Nord (m)', 'float', 0.0, (-200, 200)),
        ('altitude', 'Altitude (m)', 'float', 4.0, (1.5, 30))]),
    ('patrol', 'Patrouille point(s) d\'intérêt', [
        ('radius', 'Rayon de l\'orbite (m)', 'float', 8.0, (3, 50)),
        ('turns', 'Tours par point (0 = sans fin)', 'float', 1.0, (0, 20)),
        ('speed', 'Vitesse (m/s)', 'float', 2.0, (0.5, 6)),
        ('direction', 'Sens', 'choice', 'horaire', ['horaire', 'anti-horaire']),
        ('altitude', 'Altitude (m)', 'float', 4.0, (1.5, 30))]),
    ('perimeter', 'Patrouille périmètre auto', [
        ('margin', 'Marge autour des points (m)', 'float', 8.0, (3, 50)),
        ('turns', 'Tours (0 = sans fin)', 'float', 0.0, (0, 20)),
        ('speed', 'Vitesse (m/s)', 'float', 2.5, (0.5, 6)),
        ('direction', 'Sens', 'choice', 'horaire', ['horaire', 'anti-horaire']),
        ('camera', 'Caméra', 'choice', 'avant', ['avant', 'interieur']),
        ('altitude', 'Altitude (m)', 'float', 4.0, (1.5, 30))]),
    ('search', 'Fouille autonome', [
        ('size', 'Demi-côté de la zone (m)', 'float', 30.0, (10, 80)),
        ('altitude', 'Altitude (m)', 'float', 4.0, (1.5, 30))]),
    ('find', 'Trouve et suis', [
        ('who', 'Qui ? (nom, Pxxx, * = n\'importe qui)', 'people', '*', None),
        ('distance', 'Distance de suivi (m)', 'float', 6.0, (3, 20)),
        ('size', 'Zone de recherche, demi-côté (m)', 'float', 30.0, (10, 80)),
        ('altitude', 'Altitude (m)', 'float', 4.0, (1.5, 30))]),
    ('inspect', 'Inspecte', [
        ('target', 'Objet connu', 'objects', '', None),
        ('radius', 'Rayon (m, 0 = auto)', 'float', 0.0, (0, 30)),
        ('alt_low', 'Altitude basse (m)', 'float', 2.5, (1.5, 30)),
        ('alt_high', 'Altitude haute (m)', 'float', 6.0, (1.5, 30)),
        ('speed', 'Vitesse (m/s)', 'float', 1.5, (0.5, 4))]),
    ('home', 'Retour à la base', [
        ('altitude', 'Altitude (m)', 'float', 4.0, (1.5, 30))]),
    ('land', 'Atterrissage d\'urgence', []),
]


def set_default_altitude(altitude):
    """Altitude proposée par défaut dans toutes les missions (décalée par drone en essaim)."""
    for i, (key, title, params) in enumerate(MISSIONS):
        MISSIONS[i] = (key, title, [(n, l, t, altitude if n == 'altitude' else d, o)
                                    for n, l, t, d, o in params])
