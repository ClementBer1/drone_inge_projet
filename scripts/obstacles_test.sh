#!/bin/bash
# Obstacles hauts (8 m) sur le trajet de la mission de recherche.
# bash obstacles_test.sh          -> crée    |    bash obstacles_test.sh efface -> supprime
W=baylands
rm_() { gz service -s /world/$W/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean \
          --timeout 5000 --req "name: \"$1\", type: MODEL" > /dev/null 2>&1; }
add() {  # nom x y forme(cylinder/box) dimensions
  sdf="<sdf version='1.9'><model name='$1'><static>true</static><pose>$2 $3 4 0 0 0</pose><link name='l'>"
  sdf+="<visual name='v'><geometry><$4>$5</$4></geometry></visual>"
  sdf+="<collision name='c'><geometry><$4>$5</$4></geometry></collision></link></model></sdf>"
  echo -n "$1 en ($2, $3)... "
  gz service -s /world/$W/create --reqtype gz.msgs.EntityFactory --reptype gz.msgs.Boolean \
    --timeout 5000 --req "sdf: \"$sdf\"" | grep -q "data: true" && echo OK || echo ÉCHEC
}
for n in poteau_1 poteau_2 mur; do rm_ $n; done
[ "$1" = "efface" ] && { echo "Obstacles effacés"; exit 0; }
add poteau_1 10 -8 cylinder "<radius>0.3</radius><length>8</length>"
add poteau_2 12  8 cylinder "<radius>0.3</radius><length>8</length>"
add mur      21  0 box      "<size>0.4 6 8</size>"
