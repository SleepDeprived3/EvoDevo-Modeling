"""
Used to see which limbs are kept without using pybullet

KJH
"""

from .AA_placement import PlacementMixin


def load_frame(io_dir):
    """Extracts body and joint blueprints used in simulation"""
    from main import load_blueprints_from_file, build_blueprint_filenames
    files = build_blueprint_filenames(io_dir, 0)
    return (load_blueprints_from_file(files['body'], 'body'),
            load_blueprints_from_file(files['joint'], 'joint'))


def prune_frame(body_blueprints, joint_blueprints):
    """(ids of bodies kept, ids of joints kept) under the builder's limb-overlap rule."""
    bodies, joints, _ = PlacementMixin._resolve_body_placements_and_prune(body_blueprints, joint_blueprints)
    return [b.id for b in bodies], [j.id for j in joints]
