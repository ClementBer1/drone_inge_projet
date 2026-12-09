"""Tableau de bord du drone : une seule fenêtre avec
  - à gauche : la CARTE vue de dessus (obstacles, trajectoires, personnes, cible...)
               clic gauche = aller ici, Maj+clic = étapes (Entrée pour partir, Échap pour effacer)
  - en haut à droite : la VUE FPV (caméra du drone, détections, identités, cible)
               clic gauche = désigner une cible (glisser = encadrer), clic droit = "va là"
  - en bas à droite : les PARAMÈTRES DE VOL (batterie, vitesse, position, vent, attitude...)
               et le JOURNAL DES PERSONNES trouvées pendant le vol, avec l'heure.

Touches : h = vol stationnaire, l = atterrir, c = annuler la cible, s = capture d'écran.
(La loupe ou la croix de la barre d'outils doivent être désactivées pour cliquer.)

À lancer à la place de mission_map et fpv_view :
    ros2 launch drone_basics drone.launch.py with_gui:=false
    ros2 run drone_basics dashboard --ros-args -p use_sim_time:=true
"""

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'xcb')

import math
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import matplotlib.pyplot as plt
import rclpy
from matplotlib.patches import Rectangle
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import BatteryState, Imu, NavSatFix
from vision_msgs.msg import Detection3DArray

from drone_basics.ui.fpv_view import FpvView
from drone_basics.ui.mission_map import MissionData, MissionMap

# 'c' sert à annuler la cible : on retire le raccourci matplotlib (retour arrière)
for _key, _name in (('c', 'keymap.back'),):
    if _key in plt.rcParams[_name]:
        plt.rcParams[_name].remove(_key)

try:                                  # le vent estimé par PX4 (facultatif)
    from px4_msgs.msg import Wind
except ImportError:
    Wind = None


class Telemetry(Node):
    """Les paramètres de vol et le journal des personnes trouvées."""

    def __init__(self):
        super().__init__('dashboard')
        self.lock = threading.Lock()
        self.odom = None                  # (x, y, z, cap)
        self.home_z = None
        self.history = deque(maxlen=40)   # (t, x, y, z) pour la vitesse
        self.speed = (0.0, 0.0)           # horizontale, verticale (m/s)
        self.max_speed = 0.0
        self.distance = 0.0
        self.takeoff_time = None          # début du vol (altitude > 0,5 m)
        self.battery = None               # (pourcentage, tension)
        self.battery_start = None
        self.gps = None                   # (lat, lon, alt)
        self.attitude = None              # (roulis, tangage) en degrés
        self.wind = None                  # (vitesse, direction d'où il vient, date)
        self.people = {}                  # id -> dict
        self.events = deque(maxlen=60)    # (heure, temps de vol, texte)
        self.identities_seen = False

        self.create_subscription(Odometry, '/drone/odom', self.on_odom, 10)
        self.create_subscription(BatteryState, '/drone/battery', self.on_battery, 10)
        self.create_subscription(NavSatFix, '/drone/gps', self.on_gps, 10)
        self.create_subscription(Imu, '/drone/imu', self.on_imu, qos_profile_sensor_data)
        self.create_subscription(Detection3DArray, '/people/identities_3d', self.on_identities, 10)
        self.create_subscription(Detection3DArray, '/drone/objects', self.on_objects, 10)
        if Wind is not None:
            topic = self.declare_parameter('wind_topic', '/fmu/out/wind').value
            self.create_subscription(Wind, topic, self.on_wind, qos_profile_sensor_data)

    def now(self):
        return time.time()

    def flight_time(self):
        return 0.0 if self.takeoff_time is None else self.now() - self.takeoff_time

    def log(self, text):
        self.events.append((datetime.now().strftime('%H:%M:%S'), self.flight_time(), text))

    # ---------- Réception ----------
    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        t = self.now()
        with self.lock:
            if self.home_z is None:
                self.home_z = p.z
            if self.history:
                _, x0, y0, _ = self.history[-1]
                self.distance += math.hypot(p.x - x0, p.y - y0)
            self.history.append((t, p.x, p.y, p.z))
            old = [h for h in self.history if t - h[0] >= 0.5]   # vitesse sur ~0,5 s
            if old:
                t0, x0, y0, z0 = old[-1]
                dt = t - t0
                self.speed = (math.hypot(p.x - x0, p.y - y0) / dt, (p.z - z0) / dt)
                self.max_speed = max(self.max_speed, self.speed[0])
            self.odom = (p.x, p.y, p.z, yaw)
            alt = p.z - self.home_z
            if self.takeoff_time is None and alt > 0.5:
                self.takeoff_time = t
                self.log('Décollage')

    def on_battery(self, msg):
        with self.lock:
            pct = msg.percentage * 100 if msg.percentage == msg.percentage else None   # NaN ?
            self.battery = (pct, msg.voltage)
            if self.battery_start is None and pct is not None:
                self.battery_start = pct

    def on_gps(self, msg):
        with self.lock:
            self.gps = (msg.latitude, msg.longitude, msg.altitude)

    def on_imu(self, msg):
        q = msg.orientation
        roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        with self.lock:
            self.attitude = (math.degrees(roll), math.degrees(pitch))

    def on_wind(self, msg):
        n, e = msg.windspeed_north, msg.windspeed_east
        with self.lock:   # direction météo : d'où vient le vent (0° = du nord)
            self.wind = (math.hypot(n, e), math.degrees(math.atan2(-e, -n)) % 360,
                         msg.variance_north > 0 or msg.variance_east > 0, self.now())

    def on_identities(self, msg):
        with self.lock:
            self.identities_seen = True
            for d in msg.detections:
                if d.results:
                    h = d.results[0].hypothesis
                    self.update_person(d.id, h.class_id, h.score > 0.5,
                                       d.bbox.center.position.x, d.bbox.center.position.y)

    def on_objects(self, msg):
        """Sans person_identifier : on note quand même les personnes localisées."""
        with self.lock:
            if self.identities_seen:
                return
            for d in msg.detections:
                if d.results and d.results[0].hypothesis.class_id == 'person':
                    self.update_person(d.id, 'inconnu', False,
                                       d.bbox.center.position.x, d.bbox.center.position.y)

    def update_person(self, pid, name, face, x, y):
        p = self.people.get(pid)
        if p is None:
            self.people[pid] = dict(name=name, face=face, x=x, y=y,
                                    first=datetime.now().strftime('%H:%M:%S'),
                                    first_flight=self.flight_time())
            self.log(f'{pid} trouvé(e) en ({x:.0f}, {y:.0f})'
                     + (f' : {name}' if name != 'inconnu' else ''))
            return
        if face and not p['face']:
            self.log(f'{pid} : visage relié' + (f' -> {name}' if name != 'inconnu' else ''))
        elif name != p['name'] and name != 'inconnu':
            self.log(f'{pid} reconnu(e) : {name}')
        p.update(name=name, face=face or p['face'], x=x, y=y)

    # ---------- Textes du panneau ----------
    def telemetry_text(self, mission_status, target_status, n_visible):
        with self.lock:
            lines = []
            ft = self.flight_time()
            lines.append(f'Mission     {mission_status[:34]}')
            lines.append(f'Temps vol   {int(ft // 60):02d}:{int(ft % 60):02d}')
            if self.battery is not None:
                pct, volt = self.battery
                used = (f'  (-{self.battery_start - pct:.0f} %)'
                        if pct is not None and self.battery_start is not None else '')
                lines.append(f'Batterie    {pct:.0f} %  {volt:.1f} V{used}' if pct is not None
                             else f'Batterie    {volt:.1f} V')
            else:
                lines.append('Batterie    --')
            if self.odom is not None:
                x, y, z, yaw = self.odom
                cap = (90 - math.degrees(yaw)) % 360        # 0° = nord, 90° = est
                lines.append(f'Position    x {x:6.1f}  y {y:6.1f} m')
                lines.append(f'Altitude    {z - self.home_z:5.1f} m')
                lines.append(f'Cap         {cap:5.0f} °')
                lines.append(f'Vitesse     {self.speed[0]:4.1f} m/s  '
                             f'({self.speed[0] * 3.6:4.1f} km/h)')
                lines.append(f'Vit. vert.  {self.speed[1]:+4.1f} m/s')
                lines.append(f'Vit. max    {self.max_speed:4.1f} m/s')
                lines.append(f'Distance    {self.distance:5.0f} m')
            else:
                lines.append('Position    -- (pas de /drone/odom)')
            if self.attitude is not None:
                lines.append(f'Roulis/tang {self.attitude[0]:+5.1f}° / {self.attitude[1]:+5.1f}°')
            if self.wind is not None and self.now() - self.wind[3] < 5:
                speed, frm, valid = self.wind[:3]
                lines.append(f'Vent        {speed:4.1f} m/s, vient de {frm:3.0f}°'
                             + ('' if valid else ' (non estimé)'))
            else:
                lines.append('Vent        non publié par PX4')
            if self.gps is not None:
                lines.append(f'GPS         {self.gps[0]:.6f}  {self.gps[1]:.6f}')
            lines.append(f'Vus (cam.)  {n_visible} personne(s)')
            lines.append(f'Cible clic  {target_status}')
            return '\n'.join(lines)

    def people_text(self, max_people=10, max_events=10):
        with self.lock:
            people = sorted(self.people.items(), key=lambda kv: kv[1]['first_flight'])
            lines = [f'PERSONNES TROUVÉES : {len(people)}',
                     ' id    nom          visage  vu à      (vol)']
            for pid, p in people[-max_people:]:
                ff = p['first_flight']
                lines.append(f' {pid:5s} {p["name"][:12]:12s} {"oui" if p["face"] else "-":6s}  '
                             f'{p["first"]} ({int(ff // 60):02d}:{int(ff % 60):02d})')
            lines.append('')
            lines.append('JOURNAL')
            for hour, ft, text in list(self.events)[-max_events:]:
                lines.append(f' {hour} {text[:44]}')
            return '\n'.join(lines)


class Dashboard:
    """La fenêtre : carte | FPV / paramètres | personnes."""

    def __init__(self, data, fpv, tele):
        self.data, self.fpv, self.tele = data, fpv, tele
        self.fig = plt.figure(figsize=(17, 9.5), layout='constrained')
        try:
            self.fig.canvas.manager.set_window_title('Tableau de bord du drone')
        except AttributeError:
            pass
        gs = self.fig.add_gridspec(2, 2, width_ratios=[1.0, 1.15], height_ratios=[1.0, 0.82])
        ax_map = self.fig.add_subplot(gs[:, 0])
        self.map = MissionMap(data, ax=ax_map)
        ax_map.set_title('Carte  —  clic : aller ici | Maj+clic : étapes, Entrée | h stationnaire'
                         ' | l atterrir', fontsize=9)
        self.map.help.set_visible(False)

        self.ax_fpv = self.fig.add_subplot(gs[0, 1])
        self.ax_fpv.set_title('Vue FPV  —  clic : désigner une cible (glisser = encadrer) | '
                              'clic droit : va là | c : annuler', fontsize=9)
        self.ax_fpv.set_xticks([])
        self.ax_fpv.set_yticks([])
        self.fpv_img = None
        self.fpv_size = (1280, 720)
        self.fpv_wait = self.ax_fpv.text(0.5, 0.5, 'en attente de la caméra...', ha='center',
                                         transform=self.ax_fpv.transAxes, fontsize=12)

        sub = gs[1, 1].subgridspec(1, 2, width_ratios=[0.9, 1.1])
        self.ax_tele = self.fig.add_subplot(sub[0])
        self.ax_people = self.fig.add_subplot(sub[1])
        for ax, title in ((self.ax_tele, 'Paramètres de vol'), (self.ax_people, 'Personnes')):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title, fontsize=10, weight='bold')
        self.tele_text = self.ax_tele.text(0.02, 0.98, '', va='top', family='monospace',
                                           fontsize=10, transform=self.ax_tele.transAxes)
        self.people_text = self.ax_people.text(0.02, 0.98, '', va='top', family='monospace',
                                               fontsize=9, transform=self.ax_people.transAxes)
        self.battery_bar = Rectangle((0.0, 0.0), 0.0, 0.025, transform=self.ax_tele.transAxes,
                                     color='green', clip_on=False)
        self.ax_tele.add_patch(self.battery_bar)

        self.tick = 0
        self.drawn_once = False
        self.fig.canvas.mpl_connect('draw_event', self.on_draw)
        self.fig.canvas.mpl_connect('button_press_event', self.on_press)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.fig.canvas.mpl_connect('button_release_event', self.on_release)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)

    # ---------- Mise à jour ----------
    def start(self):
        """10 fois par seconde : la vue FPV seule (rapide, « blit ») ;
        2 fois par seconde : toute la fenêtre (carte, panneaux)."""
        self.timer = self.fig.canvas.new_timer(interval=100)
        self.timer.add_callback(self.step)
        self.timer.start()

    def step(self):
        self.tick += 1
        new_image = self.update_fpv()
        full = self.tick % 5 == 1 or not self.drawn_once
        if full:
            self.update_panels()
            self.fig.canvas.draw_idle()
            return
        if new_image and self.fpv_img is not None:
            try:                                                 # redessine juste l'image
                self.ax_fpv.draw_artist(self.fpv_img)
                self.fig.canvas.blit(self.ax_fpv.bbox)
            except Exception:                                    # pas encore de rendu : tout
                self.fig.canvas.draw_idle()

    def on_draw(self, _):
        if not self.drawn_once:
            self.drawn_once = True
            self.fig.set_layout_engine('none')   # mise en page calculée une fois : plus rapide

    def update_fpv(self):
        img = self.fpv.render()
        if img is None:
            return False
        h, w = img.shape[:2]
        self.fpv_size = (w, h)
        bb = self.ax_fpv.bbox                    # image à la taille exacte de la zone d'affichage
        size = (int(bb.width), int(bb.height)) if bb.width > 50 and bb.height > 50 \
            else (640, int(640 * h / w))
        small = cv2.cvtColor(cv2.resize(img, size, interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2RGB)
        if self.fpv_img is None:
            self.fpv_img = self.ax_fpv.imshow(small, extent=(0, w, h, 0), interpolation='none')
            self.fpv_wait.set_visible(False)
        else:
            self.fpv_img.set_data(small)
            self.fpv_img.set_extent((0, w, h, 0))
        return True

    def update_panels(self):
        self.map.update(self.data.snapshot())
        n_visible = sum(1 for d in self.fpv.dets if d[0] == 'person') \
            if time.time() - self.fpv.dets_time < 1.0 else 0
        self.tele_text.set_text(self.tele.telemetry_text(self.data.status, self.fpv.target_status,
                                                         n_visible))
        self.people_text.set_text(self.tele.people_text())
        bat = self.tele.battery
        if bat is not None and bat[0] is not None:
            f = max(0.0, min(1.0, bat[0] / 100))
            self.battery_bar.set_width(f)
            self.battery_bar.set_color('green' if f > 0.5 else 'orange' if f > 0.25 else 'red')

    # ---------- Souris dans la vue FPV ----------
    def toolbar_busy(self):
        tb = self.fig.canvas.toolbar
        return tb is not None and tb.mode != ''

    def on_press(self, event):
        if event.inaxes is not self.ax_fpv or self.toolbar_busy() or event.xdata is None:
            return
        if event.button == 1:
            self.fpv.drag_start = self.fpv.drag_now = (event.xdata, event.ydata)
        elif event.button == 3:
            self.fpv.goto_pixel(event.xdata, event.ydata)

    def on_motion(self, event):
        if self.fpv.drag_start is not None and event.inaxes is self.ax_fpv \
                and event.xdata is not None:
            self.fpv.drag_now = (event.xdata, event.ydata)

    def on_release(self, event):
        if self.fpv.drag_start is None or event.button != 1:
            return
        if event.inaxes is self.ax_fpv and event.xdata is not None:
            u, v = event.xdata, event.ydata
        else:
            u, v = self.fpv.drag_now                             # relâché hors de l'image
        w, h = self.fpv_size
        self.fpv.end_drag(min(max(u, 0), w - 1), min(max(v, 0), h - 1))

    def on_key(self, event):
        if event.key == 'c':
            self.fpv.cancel_target()
            print('Cible annulée')


def main(args=None):
    rclpy.init(args=args)
    data = MissionData(node_name='dashboard_map')
    fpv = FpvView(node_name='dashboard_fpv', window=False)
    tele = Telemetry()
    executor = SingleThreadedExecutor()
    for node in (data, fpv, tele):
        executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()

    if plt.get_backend().lower() == 'agg':
        tele.get_logger().error('Aucun affichage graphique pour matplotlib : '
                                'sudo apt install python3-tk')
    board = Dashboard(data, fpv, tele)
    board.start()
    tele.get_logger().info('Tableau de bord ouvert')
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    executor.shutdown()
    for node in (data, fpv, tele):
        node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
