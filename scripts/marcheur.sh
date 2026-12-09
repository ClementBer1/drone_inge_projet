#!/bin/bash
# Ajoute (ou retire) la personne qui marche en boucle.
# bash marcheur.sh          -> ajoute    |    bash marcheur.sh efface -> retire
W=baylands
DIR="$(cd "$(dirname "$0")" && pwd)"
gz service -s /world/$W/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean \
  --timeout 5000 --req 'name: "marcheur", type: ACTOR' > /dev/null 2>&1
[ "$1" = "efface" ] && { echo "Marcheur retiré"; exit 0; }
echo -n "Ajout du marcheur... "
gz service -s /world/$W/create --reqtype gz.msgs.EntityFactory --reptype gz.msgs.Boolean \
  --timeout 30000 --req "sdf_filename: \"$DIR/marcheur.sdf\"" | grep -q "data: true" && echo OK || echo ÉCHEC
