"""
Ground plane and contact friction: rolling/spinning friction by body radius, create_ground.

KJH
"""

import pybullet as p
import numpy as np

from .AA_sim_config import CONFIG, GROUND_LATERAL_DEFAULT


class GroundMixin:
    """PyBulletWorld methods that create the ground plane."""

    # ---- Creating world objects ----
    def create_ground(self): ###
        """
        Create static ground plane at y = 0
        """
        # sets up the plane shape
        ground_shape = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=self.client)
        
        # creates the ground body (static and massless)
        ground_body = p.createMultiBody(
            baseMass = 0,
            baseCollisionShapeIndex = ground_shape,
            basePosition = [0, 0, 0], 
            physicsClientId = self.client
        )

        # setting up the collision group
        p.setCollisionFilterGroupMask(ground_body, -1, collisionFilterGroup=1, collisionFilterMask=3, physicsClientId=self.client)

        # sets the ground id and contact tracking for the ground body
        self.ground_id = ground_body
        self.contact_callback.body_touches[ground_body] = 0
        self.contact_callback.touches_point[ground_body] = np.array([0.0, 0.0, 0.0])


# Friction 

def rolling_length(radius):
    if CONFIG.friction.mode == "crr": 
        return CONFIG.friction.roll_crr * radius # larger sizes get more friction scaling linearly
    if CONFIG.friction.mode == "hertz":
        return CONFIG.friction.roll_crr * radius ** (4.0 / 3.0) # larger sizes press into the ground, covering more surface area which causes more friction
    return CONFIG.friction.rolling_friction * GROUND_LATERAL_DEFAULT

def rolling_friction_for_radius(radius):
    """Per-link rollingFriction so that the ground-contact torque limit is (rolling_length(radius) * GROUND_LATERAL_DEFAULT)"""
    if CONFIG.friction.mode == "legacy":
        return CONFIG.friction.rolling_friction
    return rolling_length(radius) / GROUND_LATERAL_DEFAULT

def spinning_friction_for_radius(radius):
    return CONFIG.friction.spin_frac * rolling_length(radius) / GROUND_LATERAL_DEFAULT