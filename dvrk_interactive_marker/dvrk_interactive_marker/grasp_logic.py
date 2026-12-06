import numpy as np

FREE = 'FREE'
GRASPED = 'GRASPED'
FALLING = 'FALLING'


class GraspableObject:

    def __init__(self, position, grasp_radius=0.008, jaw_closed=0.3,
                 jaw_open=0.5, floor_z=-0.14, gravity=9.81, classifier=None):
        if jaw_closed >= jaw_open:
            raise ValueError('jaw_closed legyen kisebb, mint jaw_open')
        self.position = np.asarray(position, dtype=float).reshape(3).copy()
        self.grasp_radius = grasp_radius
        self.jaw_closed = jaw_closed
        self.jaw_open = jaw_open
        self.floor_z = floor_z
        self.gravity = gravity
        # None: kezzel irt szabaly (gomb a TCP korul, grasp_radius sugarral)
        # kulonben egy tanult modell dont (learned_grasp.GraspClassifier)
        self.classifier = classifier

        self.state = FREE
        self._offset = np.zeros(3)     # targy - TCP a megfogas pillanataban
        self._vz = 0.0                 # esesi sebesseg
        self._jaw_was_open = False     # volt-e nyitva a csipesz a megfogas elott

    # ------------------------------------------------------------------ API
    def distance_to(self, tcp_position):
        return float(np.linalg.norm(np.asarray(tcp_position, float) - self.position))

    def in_grasp_zone(self, tcp_position):
        """A targy a csipesz pofai kozott van-e, vagyis zarasra megfogna-e.

        Ez az egyetlen pont, ahol a szabaly es a tanult modell kulonbozik:
        az allapotgep (nyitva volt -> zar -> GRASPED) mindket esetben ugyanaz.
        """
        tcp = np.asarray(tcp_position, float).reshape(3)
        if self.classifier is None:
            return self.distance_to(tcp) <= self.grasp_radius
        return self.classifier.predict(self.position - tcp)

    def set_position(self, position):
        """Kezi mozgatas (az RViz-es huzasbol). Megfogott targyat nem lehet
        elhuzni, ilyenkor False-szal ter vissza."""
        if self.state == GRASPED:
            return False
        self.position = np.asarray(position, dtype=float).reshape(3).copy()
        self.state = FREE
        self._vz = 0.0
        return True

    def drop(self):
        """Kenyszeritett elengedes (pl. menubol)."""
        if self.state == GRASPED:
            self._release()

    def update(self, tcp_position, jaw_angle, dt):
        """Egy szimulacios lepes. Visszater: (allapot, esemeny) ahol az esemeny
        None, 'grasped', 'released' vagy 'landed'."""
        event = None
        tcp = None if tcp_position is None else np.asarray(tcp_position, float).reshape(3)

        if jaw_angle is not None and jaw_angle > self.jaw_open:
            self._jaw_was_open = True

        if self.state == FREE:
            if (tcp is not None and jaw_angle is not None
                    and jaw_angle < self.jaw_closed
                    and self._jaw_was_open
                    and self.in_grasp_zone(tcp)):
                self.state = GRASPED
                self._offset = self.position - tcp
                event = 'grasped'

        elif self.state == GRASPED:
            if tcp is not None:
                self.position = tcp + self._offset
            if jaw_angle is not None and jaw_angle > self.jaw_open:
                self._release()
                event = 'released'

        elif self.state == FALLING:
            self._vz -= self.gravity * dt
            self.position[2] += self._vz * dt
            if self.position[2] <= self.floor_z:
                self.position[2] = self.floor_z
                self._vz = 0.0
                self.state = FREE
                event = 'landed'

        # zaras utan "elhasznalodik" a nyitott allapot, ujra ki kell nyitni
        if jaw_angle is not None and jaw_angle < self.jaw_closed:
            self._jaw_was_open = False

        return self.state, event

    # -------------------------------------------------------------- belso
    def _release(self):
        self._offset = np.zeros(3)
        self._vz = 0.0
        if self.position[2] > self.floor_z + 1e-4:
            self.state = FALLING
        else:
            self.position[2] = max(self.position[2], self.floor_z)
            self.state = FREE