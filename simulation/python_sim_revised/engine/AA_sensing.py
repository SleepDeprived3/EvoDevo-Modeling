"""
Touch sensing: contact callback, sensor frames, contact/load states, sensor output.

Moved from physics_engine_revised.py; see that file for the module layout.
"""

import pybullet as p
import numpy as np
import math

from .AA_sim_config import CONFIG




# ---- A class that defines part contact ----
# originally from - NoiseWorld.cpp


class ContactCallback:
    """Manages collision detection and touch tracking"""
    def __init__(self):
        self.body_touches = {}
        self.touches_point = {}
        # Contact points this step, per (body, link): list of (world point, contact distance).
        self.contact_points = {}

    def check_collisions(self, physics_client):
        """Check all collisions and update body_touches"""
        contacts = (p.getContactPoints(physicsClientId = physics_client))
        
        # reset all contacts
        self.contact_points = {}
        for body_id in self.body_touches:
            self.body_touches[body_id] = 0
            self.touches_point[body_id] = np.array([0.0, 0.0, 0.0])
        
        # process current contacts
        for contact in contacts:

            # finding the bodies and links that are contacting + the position on each body that is beng contacted
            body_id_a = contact[1]
            body_id_b = contact[2]
            link_index_a = contact[3]
            link_index_b = contact[4]
            contact_point_a = np.array(contact[5]) 
            contact_point_b = np.array(contact[6])
            contact_distance = float(contact[8])
            self.contact_points.setdefault((body_id_a, link_index_a), []).append(
                (contact_point_a, contact_distance))
            self.contact_points.setdefault((body_id_b, link_index_b), []).append(
                (contact_point_b, contact_distance))
            
            # map tracking directly to unique (body, link) configurations <--------------------- TODO:
            self.body_touches[(body_id_a, link_index_a)] = 1
            self.touches_point[(body_id_a, link_index_a)] = contact_point_a
            
            self.body_touches[(body_id_b, link_index_b)] = 1
            self.touches_point[(body_id_b, link_index_b)] = contact_point_b




class SensingMixin:
    """PyBulletWorld methods for touch sensors."""


    def add_sensor(self, sensor_part): #<----------------------------------------------------------DO I NEED
        """
        Add a touch sensor to a body
        """
        self.sensors.append(sensor_part)
    

    def PointWorldToLocal(self, bodyIndex, point): ###
        """
        Convert a point from world coordinates to local coordinates for a given body
        """
        if bodyIndex in self.bodies:
            # find the body index
            link_idx = self.bodies[bodyIndex]

            # if the body is the base body
            if link_idx == -1:
                position, orientation = p.getBasePositionAndOrientation(
                    self.robot_id, 
                    physicsClientId=self.client
                )
            # if the body is a child body
            else:
                state = p.getLinkState(
                    self.robot_id, 
                    link_idx, 
                    physicsClientId=self.client
                )
                position, orientation = state[4], state[5] # worldLinkFramePosition, worldLinkFrameOrientation
            
            # invert the transform (gets inverse position and orientation)
            inv_pos, inv_orn = p.invertTransform(position, orientation)

            # apply inverse transform to the point (includes both rotation and translation)
            point_local = np.array(p.multiplyTransforms(inv_pos, inv_orn, point, [0, 0, 0, 1])[0])
            return point_local
        
        return np.array([0.0, 0.0, 0.0]) # surely returning zeros like this in null cases will have no unintended consequences


    

    def AxisWorldToLocal(self, bodyIndex, axis): ###
        """
        Convert an axis from world coordinates to local coordinates for a given body
        """
        if bodyIndex in self.bodies:
            # find the link index
            link_idx = self.bodies[bodyIndex]

            # for the base body
            if link_idx == -1:
                _, orientation = p.getBasePositionAndOrientation(
                    self.robot_id, 
                    physicsClientId = self.client
                )
            
            # for all child bodies
            else:
                state = p.getLinkState(
                    self.robot_id, 
                    link_idx, 
                    physicsClientId = self.client
                )
                orientation = state[5]

            # invert the vector to get the inverse rotation
            inv_orientation = p.invertTransform([0, 0, 0], orientation)[1]

            # apply inverse rotation to convert from world to local coordinates
            axis_local = p.rotateVector(inv_orientation, axis)
            return axis_local
        return axis
    


    def _body_center_frame(self, body_id):
        """World position and orientation of a body part's sphere centre."""
        link_idx = self.bodies[body_id]
        if link_idx == -1:
            return p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)
        state = p.getLinkState(self.robot_id, link_idx, computeForwardKinematics=1,
                               physicsClientId=self.client)
        return state[0], state[1]

    def _sensor_contact_states(self):
        """Per sensor: 1 if any contact on its body lies inside its receptive field, else 0."""
        states = [0] * len(self.sensors)
        frames = {}
        for sensor_idx, sensor in enumerate(self.sensors):
            if sensor.body_id not in self.bodies:
                continue
            link_idx = self.bodies[sensor.body_id]
            points = self.contact_callback.contact_points.get((self.robot_id, link_idx), [])
            points = [pt for pt, dist in points if dist <= CONFIG.sensor.contact_margin]
            if not points:
                continue
            direction = np.array([sensor.x, sensor.y, sensor.z], dtype=float)
            norm = np.linalg.norm(direction)
            if norm < 1e-9:
                continue
            direction /= norm
            if sensor.body_id not in frames:
                pos, orn = self._body_center_frame(sensor.body_id)
                rot = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
                frames[sensor.body_id] = (np.array(pos), rot)
            centre, rot = frames[sensor.body_id]
            for pt in points:
                local = rot.T @ (np.asarray(pt) - centre)   # world -> body frame
                local_norm = np.linalg.norm(local)
                if local_norm < 1e-12:
                    continue
                if float(np.dot(local / local_norm, direction)) >= CONFIG.sensor.receptive_cos:
                    states[sensor_idx] = 1
                    break
        return states

    def _sensor_load_states(self):
        """Graded load per sensor: normal force of contacts inside the
        receptive field / total robot weight, clipped to 1."""
        if not hasattr(self, '_robot_weight'):
            m = sum(p.getDynamicsInfo(self.robot_id, li, physicsClientId=self.client)[0]
                    for li in range(-1, p.getNumJoints(self.robot_id, physicsClientId=self.client)))
            self._robot_weight = max(1e-9, m * abs(self.gravity if hasattr(self, 'gravity') else 10.0))
        out = [0.0] * len(self.sensors)
        frames = {}
        for si, sensor in enumerate(self.sensors):
            if sensor.body_id not in self.bodies:
                continue
            li = self.bodies[sensor.body_id]
            cps = p.getContactPoints(bodyA=self.robot_id, linkIndexA=li, physicsClientId=self.client)
            if not cps:
                continue
            d = np.array([sensor.x, sensor.y, sensor.z], dtype=float); n = np.linalg.norm(d)
            if n < 1e-9:
                continue
            d /= n
            if sensor.body_id not in frames:
                pos, orn = self._body_center_frame(sensor.body_id)
                frames[sensor.body_id] = (np.array(pos), np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3))
            centre, rot = frames[sensor.body_id]
            f = 0.0
            for cp in cps:
                if cp[8] > CONFIG.sensor.contact_margin:
                    continue
                local = rot.T @ (np.asarray(cp[5]) - centre); ln = np.linalg.norm(local)
                if ln > 1e-12 and float(np.dot(local / ln, d)) >= CONFIG.sensor.receptive_cos:
                    f += cp[9]
            out[si] = min(1.0, f / self._robot_weight)
        return out

    def prime_sensors(self):
        """Record the current contact state as the previous state without emitting output."""
        self.sensor_contact_state = self._sensor_contact_states()
        self._sensor_prev_contact = list(self.sensor_contact_state)
        self._sensor_pulse_left = [0] * len(self.sensors)
        self._sensor_filt = [float(c) for c in self.sensor_contact_state]

    def detect_sensor_touches(self):
        """Update self.sensor_touches (the ANN inputs) according to SENSOR_MODE."""
        current = self._sensor_contact_states()
        self.sensor_contact_state = current
        if CONFIG.sensor.mode == "load":
            raw = self._sensor_load_states()
            tau = CONFIG.sensor.time_constant
            if tau > 0:
                # receptor/afferent low-pass (first order, time constant tau s)
                prev = getattr(self, '_sensor_filt', None)
                if prev is None or len(prev) != len(raw):
                    prev = list(raw)
                k = min(1.0, self.dt / tau)
                raw = [a + k * (b - a) for a, b in zip(prev, raw)]
                self._sensor_filt = list(raw)
            self.sensor_touches = raw
            return
        if CONFIG.sensor.mode == "tonic":
            tau = CONFIG.sensor.time_constant
            if tau > 0:
                # Optional afferent low-pass on the 0/1 contact signal (SENSOR_TAU).
                prev = getattr(self, '_sensor_filt', None)
                if prev is None or len(prev) != len(current):
                    prev = [float(c) for c in current]
                k = 1.0 - math.exp(-self.dt / tau)
                out = [a + k * (float(b) - a) for a, b in zip(prev, current)]
                self._sensor_filt = list(out)
                self.sensor_touches = out
            else:
                self.sensor_touches = list(current)
            return

        prev = getattr(self, '_sensor_prev_contact', None)
        if prev is None or len(prev) != len(current):
            # never primed (e.g. run without settle()): treat the robot as
            # having started out of contact, so first ground contact is an onset
            prev = [0] * len(current)
            self._sensor_pulse_left = [0] * len(current)
        pulses = self._sensor_pulse_left
        for i, (now, before) in enumerate(zip(current, prev)):
            if now != before:
                pulses[i] = CONFIG.sensor.pulse_steps
        self.sensor_touches = [1 if left > 0 else 0 for left in pulses]
        self._sensor_pulse_left = [max(0, left - 1) for left in pulses]
        self._sensor_prev_contact = list(current)
