
import os

from abmarl.examples.sim.maze_navigation import MazeNavigationAgent, MazeNavigationSim
from abmarl.sim.gridworld.agent import GridWorldAgent
from abmarl.managers import AllStepManager
from abmarl.external import MultiAgentWrapper

object_registry = {
    'N': lambda n: MazeNavigationAgent(
        id='navigator',
        encoding=1,
        view_range=2,
        render_color='blue',
    ),
    'T': lambda n: GridWorldAgent(
        id='target',
        encoding=3,
        render_color='green'
    ),
    'W': lambda n: GridWorldAgent(
        id=f'wall{n}',
        encoding=2,
        blocking=True,
        render_shape='s'
    )
}

file_name = os.path.join(os.path.dirname(__file__), 'maze.txt')
sim = MultiAgentWrapper(
    AllStepManager(
        MazeNavigationSim.build_sim_from_file(
            file_name,
            object_registry,
            overlapping={1: {3}, 3: {1}},
            states={'PositionState'},
            observers={'PositionCenteredEncodingObserver'}
        )
    )
)


sim_name = "MazeNavigation"
from ray.tune.registry import register_env
register_env(sim_name, lambda sim_config: sim)


policies = {
    'navigator': (
        None,
        sim.sim.agents['navigator'].observation_space,
        sim.sim.agents['navigator'].action_space,
        {}
    )
}


def policy_mapping_fn(agent_id, *args, **kwargs):
    return 'navigator'


# Experiment parameters
params = {
    'experiment': {
        'title': f'{sim_name}',
        'sim_creator': lambda config=None: sim,
    },
    'ray_tune': {
        'run_or_experiment': 'PPO',
        'checkpoint_freq': 5,
        'checkpoint_at_end': True,
        'stop': {
            'episodes_total': 2000,
        },
        'verbose': 2,
        'config': {
            # --- Simulation ---
            'disable_env_checking': False,
            'env': sim_name,
            'horizon': 200,
            'env_config': {},
            # --- Multiagent ---
            'multiagent': {
                'policies': policies,
                'policy_mapping_fn': policy_mapping_fn,
            },
            # "lr": 0.0001,
            # --- Parallelism ---
            # Number of environment runners per experiment: int
            "num_env_runners": 7,
            # Number of simulations that each environment runner starts: int
            "num_envs_per_env_runner": 1, # This must be 1 because we are not "threadsafe"
        },
    }
}
