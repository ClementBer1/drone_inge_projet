#!/bin/bash
# Une haie de 5 m de haut et 24 m de long, en travers de la zone de test :
# trop longue pour être contournée facilement, assez basse pour être SURVOLÉE (2,5D).
# bash haie_test.sh          -> crée    |    bash haie_test.sh efface -> supprime
W=baylands
gz service -s /world/$W/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean \
  --timeout 5000 --req 'name: "haie", type: MODEL' > /dev/null 2>&1
[ "$1" = "efface" ] && { echo "Haie supprimée"; exit 0; }
sdf="<sdf version='1.9'><model name='haie'><static>true</static><pose>17 0 2.5 0 0 0</pose><link name='l'>"
sdf+="<visual name='v'><geometry><box><size>0.6 24 5</size></box></geometry>"
sdf+="<material><diffuse>0.1 0.5 0.1 1</diffuse><ambient>0.1 0.5 0.1 1</ambient></material></visual>"
sdf+="<collision name='c'><geometry><box><size>0.6 24 5</size></box></geometry></collision></link></model></sdf>"
echo -n "Haie (5 m de haut, 24 m de long) en x = 17... "
gz service -s /world/$W/create --reqtype gz.msgs.EntityFactory --reptype gz.msgs.Boolean \
  --timeout 5000 --req "sdf: \"$sdf\"" | grep -q "data: true" && echo OK || echo ÉCHEC
