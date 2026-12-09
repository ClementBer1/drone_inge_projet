#!/bin/bash
# Prépare le modèle PX4 de la caméra OAK-D Lite pour l'essaim. À relancer sans risque :
# on repart toujours du modèle d'origine (copie model.sdf.original).
#
# 1) Profondeur : le modèle d'origine publie sur le topic Gazebo « /depth_camera », LE MÊME
#    pour tous les drones. On enlève ce nom fixe : chaque drone publie alors sur
#    /world/<monde>/model/x500_depth_<n>/link/camera_link/sensor/StereoOV7251/depth_image
# 2) Allègement : Gazebo dessine les images de chaque caméra de chaque drone ; c'est son
#    plus gros travail. On réduit la caméra couleur (1920 x 1080 -> 640 x 360 par défaut)
#    et la cadence des deux caméras. Le champ de vision ne change pas.
#
# Utilisation : bash preparer_essaim_px4.sh            (réglages par défaut ci-dessous)
#               LARGEUR=960 HAUTEUR=540 IMAGES_S=15 bash preparer_essaim_px4.sh
#               bash preparer_essaim_px4.sh annuler    (remet le modèle d'origine)
# Puis relancer Gazebo (lancer_essaim_px4.sh). Pour UN seul drone aussi :
#               ros2 launch drone_basics drone.launch.py depth_scoped:=true

PX4_DIR=${PX4_DIR:-~/PX4-Autopilot}
SDF="$PX4_DIR/Tools/simulation/gz/models/OakD-Lite/model.sdf"
LARGEUR=${LARGEUR:-640}          # caméra couleur, en pixels
HAUTEUR=${HAUTEUR:-360}
IMAGES_S=${IMAGES_S:-15}         # images par seconde de la caméra couleur
PROFONDEUR_S=${PROFONDEUR_S:-10} # images par seconde de la caméra de profondeur

[ -f "$SDF" ] || { echo "Modèle introuvable : $SDF (régler PX4_DIR=...)"; exit 1; }

if [ "$1" = "annuler" ]; then
  [ -f "$SDF.original" ] || { echo "Pas de copie d'origine : rien à annuler"; exit 1; }
  cp "$SDF.original" "$SDF" && echo "Modèle d'origine remis : $SDF"
  exit 0
fi

[ -f "$SDF.original" ] || cp "$SDF" "$SDF.original"

python3 - "$SDF.original" "$SDF" "$LARGEUR" "$HAUTEUR" "$IMAGES_S" "$PROFONDEUR_S" <<'EOF'
import re, sys
src, dst, w, h, hz, depth_hz = sys.argv[1:]
sdf = open(src).read()

def edit_sensor(sdf, name, changes):
    m = re.search(r'<sensor[^>]*name="%s".*?</sensor>' % name, sdf, re.S)
    if not m:
        sys.exit(f'Capteur {name} introuvable dans le modèle : rien modifié')
    block = m.group(0)
    for tag, value in changes.items():
        block, n = re.subn(r'<%s>[^<]*</%s>' % (tag, tag), f'<{tag}>{value}</{tag}>', block)
        if n == 0:
            print(f'  (pas de <{tag}> dans {name})')
    return sdf[:m.start()] + block + sdf[m.end():]

sdf = sdf.replace('<topic>depth_camera</topic>', '')
sdf = edit_sensor(sdf, 'IMX214', {'width': w, 'height': h, 'update_rate': hz})
sdf = edit_sensor(sdf, 'StereoOV7251', {'update_rate': depth_hz})
open(dst, 'w').write(sdf)
print(f'Caméra couleur : {w} x {h}, {hz} images/s ; profondeur : {depth_hz} images/s')
EOF
[ $? -eq 0 ] || exit 1
echo "Modèle corrigé : $SDF (copie d'origine : $SDF.original)"
echo "Relancer Gazebo pour en profiter. Vérifier :  gz topic -l | grep depth"
