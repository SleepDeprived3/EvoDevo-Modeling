"""Counterfactual controller patches for the PyBullet engine (experiments only).
Neither patch touches fitness/save_position.

SENSORFIX : touch sensors read contact points in the sphere's own (COM) frame,
            like legacy did, instead of the link/joint frame, and use a
            receptive field that scales with body size (0.35*size) instead
            of a fixed 0.1 box.
CLOCK=f   : sensor slot 0 of every robot is driven by a square-wave pacemaker
            (on when sin(2*pi*f*t) > 0), routed through the genome's own evolved
            s2n/s2j weights for that slot -- a minimal central-pattern input.
"""
import math
import numpy as np
import pybullet as p


def apply(pe, flags):
    W = pe.PyBulletWorld
    if 'SENSORFIX' in flags:
        def detect(self):
            self.sensor_touches = [0] * len(self.sensors)
            for idx, s in enumerate(self.sensors):
                li = self.bodies[s.body_id]
                key = (self.robot_id, li)
                if self.contact_callback.body_touches.get(key) != 1:
                    continue
                if li == -1:
                    pos, orn = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)
                else:
                    st = p.getLinkState(self.robot_id, li, physicsClientId=self.client)
                    pos, orn = st[0], st[1]
                ip, io = p.invertTransform(pos, orn)
                lp = np.array(p.multiplyTransforms(ip, io, self.contact_callback.touches_point[key], [0, 0, 0, 1])[0])
                b = next(bb for bb in self.body_parts if bb.id == s.body_id)
                sv = np.array([s.x, s.y, s.z]) * b.size
                if np.all(np.abs(lp - sv) <= 0.35 * b.size):
                    self.sensor_touches[idx] = 1
        W.detect_sensor_touches = detect
    clock = [f for f in flags if f.startswith('CLOCK=')]
    if clock:
        freq = float(clock[0].split('=')[1])
        base_detect = W.detect_sensor_touches

        def detect_clock(self):
            base_detect(self)
            if self.sensor_touches:
                t = self.time_step * self.dt
                self.sensor_touches[0] = 1 if math.sin(2 * math.pi * freq * t) > 0 else 0
        W.detect_sensor_touches = detect_clock
