"""
Robot part blueprints (bodies, joints, sensors) and the invalid-body-plan error.

Moved from physics_engine_revised.py; see that file for the module layout.
"""





class BodyPart: ###
    """
    Represents a rigid body (sphere) in the simulation
    Properties include the sphere's ID, position (x,y,z), and size (radius)
    """
    def __init__(self, id, x, y, z, size):
        self.id = id
        self.x = x
        self.y = y
        self.z = z
        self.size = size




class JointPart: ###
    """
    Represents a hinge constraint between two bodies
    Properties include the joint's ID, connecting bodies, 
    and constraint parameters (location, flexion limits, associated motor)
    """
    def __init__(self, id, base_body, other_body, px, py, pz, 
                 ax, ay, az, lower_limit, upper_limit, motor):
        self.id = id
        self.base_body = base_body
        self.other_body = other_body
        self.px = px
        self.py = py
        self.pz = pz
        self.ax = ax
        self.ay = ay
        self.az = az
        self.lower_limit = lower_limit
        self.upper_limit = upper_limit
        self.motor = motor

        # Set when the geometric range-of-motion clamp narrowed the evolved range (for
        # diagnostics).
        self.geometric_theta_max = None
        self.evolved_lower_limit = None
        self.evolved_upper_limit = None

        # Set when the evolved range arrived inverted (lower > upper) and was sorted.
        self.genome_limits_were_inverted = False

        # Genome-rigid joint (lower == upper): built as JOINT_FIXED at its clamped lock angle.
        self.is_rigid = False
        self.fixed_angle = 0.0
        self.fixed_angle_fell_back = False

        # Raw geometry recorded by the range-of-motion clamp, for diagnostics.
        self.clamp_diag_parent_radius = None
        self.clamp_diag_child_radius = None
        self.clamp_diag_axis_dot_mount = None  # None when the hinge axis was zero-length
        self.clamp_diag_theta_max = None

        # Pivot-to-child-centre distance recorded by the clamp, for diagnostics.
        self.clamp_diag_child_pivot_offset = None

class SensorPart: ###
    """
    Represents a touch sensor attached to a body
    Properties include the sensor's ID, associated body, and relative position (x,y,z)
    """
    def __init__(self, id, body_id, x, y, z):
        self.id = id
        self.body_id = body_id
        self.x = x
        self.y = y
        self.z = z


class InvalidBodyPlanError(ValueError):
    """Raised when an evolved blueprint begins with intersecting spheres."""
