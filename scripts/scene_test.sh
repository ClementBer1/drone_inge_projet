#!/bin/bash
# Place des personnes et des voitures devant le drone dans Baylands.
# Le drone démarre en (0, 0) et regarde vers les x positifs.
# Utilisation : bash scene_test.sh          (crée la scène)
#               bash scene_test.sh efface   (supprime tout)

WORLD=baylands
FUEL=https://fuel.gazebosim.org/1.0/OpenRobotics/models

# spawn <nom> <modèle Fuel> <x> <y> <cap en degrés>
spawn() {
  local qz qw
  read qz qw < <(python3 -c "import math; a=math.radians($5)/2; print(math.sin(a), math.cos(a))")
  echo -n "Création de $1 ($2) en ($3, $4)... "
  gz service -s /world/$WORLD/create --reqtype gz.msgs.EntityFactory --reptype gz.msgs.Boolean \
    --timeout 60000 \
    --req "sdf_filename: \"$FUEL/$2\", name: \"$1\", pose: {position: {x: $3, y: $4, z: 0}, orientation: {z: $qz, w: $qw}}" \
    | grep -q "data: true" && echo "OK" || echo "ÉCHEC"
}

remove() {
  gz service -s /world/$WORLD/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean \
    --timeout 5000 --req "name: \"$1\", type: MODEL" > /dev/null 2>&1
}

NOMS="personne_1 personne_2 personne_3 personne_4 voiture_1 voiture_2 voiture_3"
for n in $NOMS; do remove $n; done          # repart d'une scène propre
[ "$1" = "efface" ] && { echo "Scène effacée"; exit 0; }

#      nom         modèle             x    y   cap
spawn personne_1 "Casual female"     6    0   180    # face au drone
spawn personne_2 "Standing person"   9    2.5 200
spawn personne_3 "Walking person"   12   -3    90    # de profil
spawn personne_4 "Male visitor"     15    1   160
spawn voiture_1  "Hatchback blue"   14   -7    90
spawn voiture_2  "SUV"              18    6     0
spawn voiture_3  "Pickup"           25   -2    45
echo "Scène prête."
