#!/bin/bash
# Lance Gazebo et N drones PX4 (x500_depth) côte à côte, chacun sa propre instance PX4.
#
# Utilisation : bash lancer_essaim_px4.sh [N]        (N = 3 par défaut)
#   Drone n (1..N) : instance PX4 n, identifiant MAVLink n+1, topics ROS /uav_n/fmu/...,
#                    modèle Gazebo x500_depth_n, posé en (x = 0, y = ESPACEMENT*(n-1)).
#   Ctrl+C arrête tous les drones (Gazebo se ferme avec le drone 1).
# HEADLESS=1 bash lancer_essaim_px4.sh 3 : sans la fenêtre 3D de Gazebo (gros gain de
#   calcul ; les drones restent visibles sur la carte des postes de pilotage).
# Prérequis : PX4 déjà compilé (make px4_sitl) et scripts/preparer_essaim_px4.sh lancé.
# Puis :  ros2 launch drone_basics swarm.launch.py nb_drones:=N
#         ros2 launch drone_basics pilotage.launch.py nb_drones:=N

N=${1:-3}
PX4_DIR=${PX4_DIR:-~/PX4-Autopilot}
WORLD=${PX4_GZ_WORLD:-baylands}
ESPACEMENT=${ESPACEMENT:-4}          # m entre deux drones au décollage
AUTOSTART=4002                      # airframe gz_x500_depth
# PX4 refuse d'armer sans station sol MAVLink (« Preflight Fail: No connection to the GCS »)
# quand NAV_DLL_ACT n'est pas à 0. En simulation, les ordres viennent de ROS 2 : on lève
# cette exigence. (Autre solution : ouvrir QGroundControl, qui se connecte aux N drones.)
export PX4_PARAM_NAV_DLL_ACT=${PX4_PARAM_NAV_DLL_ACT:-0}
PX4="$PX4_DIR/build/px4_sitl_default/bin/px4"

[ -x "$PX4" ] || { echo "PX4 non compilé : cd $PX4_DIR && make px4_sitl"; exit 1; }
cd "$PX4_DIR" || exit 1

# Une simulation précédente encore ouverte (Gazebo contenant déjà x500_depth_1...) bloque
# les nouveaux drones sur « Spawning Gazebo model » : on arrête tout ce qui reste.
arreter_simulation() {
  pkill -x px4 2>/dev/null
  pkill -f "px4_sitl_default/bin/px4" 2>/dev/null
  pkill -f "gz sim" 2>/dev/null
  pkill -f "gz-sim" 2>/dev/null
  pkill -f "ruby.*gz" 2>/dev/null           # « gz sim » est lancé par un script ruby
}
if pgrep -f "px4_sitl_default/bin/px4" >/dev/null || pgrep -f "gz sim" >/dev/null; then
  echo "Une simulation précédente tourne encore : arrêt (PX4 et Gazebo)..."
  arreter_simulation
  sleep 3
  pkill -9 -f "px4_sitl_default/bin/px4" 2>/dev/null
  pkill -9 -f "gz sim" 2>/dev/null
  sleep 1
fi

pids=()
trap 'echo; echo "Arrêt des drones et de Gazebo..."; kill "${pids[@]}" 2>/dev/null; arreter_simulation; wait; exit 0' INT TERM

for n in $(seq 1 "$N"); do
  y=$(( ESPACEMENT * (n - 1) ))
  echo "Drone $n : instance PX4 $n, position (0, $y), topics /uav_$n/fmu/..."
  if [ "$n" -eq 1 ]; then
    # Le premier drone démarre Gazebo avec le monde
    PX4_SYS_AUTOSTART=$AUTOSTART PX4_SIM_MODEL=gz_x500_depth PX4_GZ_WORLD=$WORLD \
      PX4_GZ_MODEL_POSE="0,$y" "$PX4" -i "$n" -d > "/tmp/px4_$n.log" 2>&1 &
    pids+=($!)
    echo -n "Attente de Gazebo (monde $WORLD)"
    until gz topic -l 2>/dev/null | grep -q "/world/$WORLD/clock"; do
      echo -n "."; sleep 1
    done
    echo " prêt"
  else
    # Les suivants s'ajoutent au monde déjà lancé
    PX4_GZ_STANDALONE=1 PX4_SYS_AUTOSTART=$AUTOSTART PX4_SIM_MODEL=gz_x500_depth \
      PX4_GZ_WORLD=$WORLD PX4_GZ_MODEL_POSE="0,$y" "$PX4" -i "$n" -d > "/tmp/px4_$n.log" 2>&1 &
    pids+=($!)
  fi
  sleep 3
done

# Vérification : chaque drone doit être apparu dans Gazebo
sleep 5
for n in $(seq 1 "$N"); do
  if tail -1 "/tmp/px4_$n.log" | grep -q "Spawning Gazebo model"; then
    echo "ATTENTION : drone $n bloqué à l'apparition dans Gazebo (voir /tmp/px4_$n.log)"
  fi
done
echo "$N drone(s) lancé(s). Journaux : /tmp/px4_<n>.log   (Ctrl+C pour tout arrêter)"
wait
