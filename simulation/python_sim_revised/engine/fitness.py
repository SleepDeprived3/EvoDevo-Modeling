"""
All methods for calculating fitness (body positions, the fitness origin and the saved distance)

KJH
"""

from pathlib import Path
import pybullet as p
import math

from .AA_sim_config import CONFIG


class FitnessMixin:
    """PyBulletWorld methods that measure and save fitness."""

    def get_body_position(self, body_id):
        """Get position of a body inside the robot multibody"""
        if body_id in self.bodies:
            # find the body index
            index = self.bodies[body_id]
            # if the body is the base body, find the position
            if index == -1:
                position, _ = p.getBasePositionAndOrientation(
                    self.robot_id, 
                    physicsClientId=self.client
                )
            # if the body is a child body, find the position
            else:
                link_state = p.getLinkState(
                    self.robot_id,
                    index,
                    physicsClientId=self.client
                )
                position = link_state[0]
            # return the position
            return position
        return None

    
    def scored_position(self):
        """NEW (2026-12-14): the horizontal point that fitness measures. FITNESS_POINT=base (default):
        the base body's centre. FITNESS_POINT=com: the robot's mass-weighted centre of mass."""
        if CONFIG.fitness.point == "com":
            total, x, y = 0.0, 0.0, 0.0
            for link in range(-1, p.getNumJoints(self.robot_id, physicsClientId=self.client)):
                mass = p.getDynamicsInfo(self.robot_id, link, physicsClientId=self.client)[0]
                if link == -1:
                    pos, _ = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)
                else:
                    pos = p.getLinkState(self.robot_id, link, physicsClientId=self.client)[0]
                total += mass; x += mass * pos[0]; y += mass * pos[1]
            return x / total, y / total
        if CONFIG.fitness.point != "base":
            raise ValueError(f"unknown FITNESS_POINT {CONFIG.fitness.point!r}")
        pos, _ = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)
        return pos[0], pos[1]

    def mark_fitness_origin(self):
        """FITNESS_MODE=sustained: re-anchor the scored origin to the base's current
        horizontal position and double the distance save_position reports, so the
        score is the second-half displacement on the full-trial scale."""
        if self.robot_id is None:
            return
        pos = self.scored_position()  # NEW (2026-12-14): base or centre of mass (FITNESS_POINT)
        self.origin_x, self.origin_y = float(pos[0]), float(pos[1])
        self._fitness_scale = 2.0


    def save_position(self, output_file, completed):
        """Write the distance travelled from the fitness origin (0 if the run did not complete)."""
        distance = 0.0
        if self.robot_id is not None and completed:
            # Get the scored position (base body by default; NEW 2026-12-14: centre of mass with FITNESS_POINT=com)
            pos = self.scored_position()
            # Calculate distance from the (possibly settle-re-anchored) origin (A^2 + B^2 = C^2)
            distance = math.sqrt(
                (pos[0] - self.origin_x) ** 2 + (pos[1] - self.origin_y) ** 2
            ) * getattr(self, '_fitness_scale', 1.0)
        output_path = Path(output_file)
        # create the file if it doesn't exist, otherwise overwrite
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # write to file
        with open(output_path, 'w') as f:
            f.write(f"{distance}\n")
        return distance
