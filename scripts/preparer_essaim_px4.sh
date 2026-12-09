#!/bin/bash
# À lancer UNE fois avant de faire voler plusieurs drones.
#
# Problème : dans le modèle PX4 de la caméra OAK-D Lite, la caméra de profondeur publie
# sur le topic Gazebo « /depth_camera », LE MÊME pour tous les drones : les images de
# profondeur de 3 drones arriveraient mélangées sur ce topic.
# Correction : on enlève ce nom fixe ; Gazebo publie alors sur un topic propre à chaque
# drone :  /world/<monde>/model/x500_depth_<n>/link/camera_link/sensor/StereoOV7251/depth_image
#
# Utilisation : bash preparer_essaim_px4.sh            (corrige le modèle, garde une copie)
#               bash preparer_essaim_px4.sh annuler    (remet le modèle d'origine)
# Ensuite, pour UN seul drone aussi :  ros2 launch drone_basics drone.launch.py depth_scoped:=true

PX4_DIR=${PX4_DIR:-~/PX4-Autopilot}
SDF="$PX4_DIR/Tools/simulation/gz/models/OakD-Lite/model.sdf"

[ -f "$SDF" ] || { echo "Modèle introuvable : $SDF (régler PX4_DIR=...)"; exit 1; }

if [ "$1" = "annuler" ]; then
  [ -f "$SDF.original" ] || { echo "Pas de copie d'origine : rien à annuler"; exit 1; }
  cp "$SDF.original" "$SDF" && echo "Modèle d'origine remis : $SDF"
  exit 0
fi

if ! grep -q "<topic>depth_camera</topic>" "$SDF"; then
  echo "Déjà corrigé (ou modèle différent) : $SDF"
  grep -n "<topic>" "$SDF"
  exit 0
fi

[ -f "$SDF.original" ] || cp "$SDF" "$SDF.original"
sed -i 's#<topic>depth_camera</topic>##' "$SDF"
echo "Modèle corrigé : $SDF (copie d'origine : $SDF.original)"
echo "Vérifier, Gazebo lancé :  gz topic -l | grep depth"
