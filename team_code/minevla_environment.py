"""Mining environment for local MineVLA closed-loop evaluation.

Reuse the route scenario and background traffic implementation from the
collection stack (liuly7002/simlingo_mine, commit 556714b03d01bd63d19d61b41e93684d95cf5330).

The evaluator still uses Bench2Drive's canonical ``leaderboard`` and
``srunner`` packages. The two collection modules are imported explicitly by
qualified name; their absolute imports therefore refer to the same active
CarlaDataProvider/behavior tree/route utility classes as the evaluator. Do not
add leaderboard_autopilot or scenario_runner_autopilot to PYTHONPATH ahead of
those canonical packages. Do not import a second CarlaDataProvider singleton.

This module changes the mining environment, not the learned policy or PID.
"""
from pathlib import Path

import numpy as np
import py_trees

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import ScenarioTriggerer
from leaderboard.utils.route_parser import DIST_THRESHOLD

# These are the actual mining collection modules, not the urban copies.
from leaderboard_autopilot.leaderboard.scenarios import route_scenario as collection_route
from scenario_runner_autopilot.srunner.scenarios import background_activity as collection_traffic

COLLECTION_REVISION = '556714b03d01bd63d19d61b41e93684d95cf5330'
EGO_BLUEPRINT = 'vehicle.cam.cam'
BACKGROUND_BLUEPRINTS = ('vehicle.cam.cam', 'vehicle.cat.cat', 'vehicle.190.190')
MIN_SPEED_CHECKPOINTS = 4
BLOCKED_TIMEOUT_S = 180.0

ROOT = Path(__file__).resolve().parents[1]
COLLECTION_ROUTE_SOURCE = ROOT / 'leaderboard_autopilot/leaderboard/scenarios/route_scenario.py'
COLLECTION_TRAFFIC_SOURCE = ROOT / 'scenario_runner_autopilot/srunner/scenarios/background_activity.py'


def validate_collection_imports():
    """Fail before launching CARLA if the wrong stack or an old source is loaded."""
    for module, expected in ((collection_route, COLLECTION_ROUTE_SOURCE),
                             (collection_traffic, COLLECTION_TRAFFIC_SOURCE)):
        if Path(module.__file__).resolve() != expected.resolve():
            raise ImportError('Incorrect mining module {}: {}'.format(module.__name__, module.__file__))
        if module.CarlaDataProvider is not CarlaDataProvider:
            raise ImportError('Mining module {} uses a second CarlaDataProvider'.format(module.__name__))
    if not hasattr(collection_traffic.BackgroundBehavior, '_get_random_custom_vehicle_bp'):
        raise ImportError('Mining background module is outdated; use the collection files from '+COLLECTION_REVISION)
    return True


def set_mining_random_seed(seed):
    """Same RNG initialization as collection CarlaDataProvider.set_random_seed.

    Operate on the active Bench2Drive provider, not a separately imported
    autopilot provider. This must precede RouteScenario construction.
    """
    seed = int(seed)
    if not 0 <= seed < 2**32:
        raise ValueError('Traffic seed must fit NumPy RandomState')
    if callable(getattr(CarlaDataProvider, 'set_random_seed', None)):
        CarlaDataProvider.set_random_seed(seed)
    else:
        CarlaDataProvider._rng = np.random.RandomState(seed)
        CarlaDataProvider._random_seed = seed
    print('[MINE ENV] CarlaDataProvider and Traffic Manager seed: {}'.format(seed), flush=True)


def check_mining_blueprints(world):
    """Never allow a missing custom vehicle to silently fall back to a sedan."""
    lib = world.get_blueprint_library()
    missing = [name for name in sorted(set((EGO_BLUEPRINT,) + BACKGROUND_BLUEPRINTS))
               if not any(bp.id == name for bp in lib.filter(name))]
    if missing:
        raise RuntimeError('CARLA is missing mining vehicle blueprints: {}. '
                           'Use the custom mining CARLA build used for data collection; '
                           'do not substitute default vehicles.'.format(', '.join(missing)))
    print('[MINE ENV] verified ego={} background={}'.format(EGO_BLUEPRINT, ', '.join(BACKGROUND_BLUEPRINTS)), flush=True)


class MiningBackgroundBehavior(collection_traffic.BackgroundBehavior):
    """Use the collector's exact single/batch/source actor spawning methods."""

    def __init__(self, ego_actor, route, debug=False, name='BackgroundActivity'):
        super().__init__(ego_actor, route, debug=debug, name=name)
        if tuple(self._custom_vehicle_blueprints) != BACKGROUND_BLUEPRINTS:
            raise RuntimeError('Unexpected collection background blueprint list: {}'.format(self._custom_vehicle_blueprints))

    def _get_random_custom_vehicle_bp(self):
        # Call the existing collection RNG, role and color implementation.
        bp = super()._get_random_custom_vehicle_bp()
        if bp.id not in BACKGROUND_BLUEPRINTS:
            raise RuntimeError('Unexpected mining background blueprint: {}'.format(bp.id))
        return bp


class MiningRouteScenario(collection_route.RouteScenario):
    """Inherit mining ego spawn and criterion settings from collection source.

    The collection route's _create_behavior imports the *canonical* urban
    background_activity module. Override only that wiring to explicitly use
    MiningBackgroundBehavior above. All other collection route methods are
    inherited; the underlying criteria implementations remain Bench2Drive's.
    """

    def __init__(self, world, config, debug_mode=0, criteria_enable=True):
        validate_collection_imports()
        check_mining_blueprints(world)
        super().__init__(world=world, config=config, debug_mode=debug_mode,
                         criteria_enable=criteria_enable)

    def _spawn_ego_vehicle(self):
        ego = super()._spawn_ego_vehicle()
        if ego is not None and ego.type_id != EGO_BLUEPRINT:
            raise RuntimeError('Expected mining ego {}, got {}'.format(EGO_BLUEPRINT, ego.type_id))
        if ego is not None:
            print('[MINE ENV] spawned ego: {}'.format(ego.type_id), flush=True)
        return ego

    def _create_behavior(self):
        # Same tree construction as the collection route (lines 377-407),
        # changing only the class used for the background behavior.
        behavior = py_trees.composites.Parallel(
            name='Route Behavior', policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ALL)
        self.behavior_node = behavior
        scenario_behaviors = []
        blackboard_list = []
        scenario_triggerer = ScenarioTriggerer(
            self.ego_vehicles[0], self.route, blackboard_list, DIST_THRESHOLD)
        behavior.add_child(scenario_triggerer)
        self.scenario_triggerer = scenario_triggerer
        behavior.add_child(MiningBackgroundBehavior(self.ego_vehicles[0], self.route,
                                                     name='BackgroundActivity'))
        behavior.add_children(scenario_behaviors)
        print('[MINE ENV] mining background traffic enabled; '
              'minimum-speed checkpoints={}, blocked timeout={} s'.format(
                  MIN_SPEED_CHECKPOINTS, BLOCKED_TIMEOUT_S), flush=True)
        return behavior
