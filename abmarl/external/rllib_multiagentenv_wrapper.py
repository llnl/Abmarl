
from gymnasium.spaces import Dict

from abmarl.sim.agent_based_simulation import ActingAgent, ObservingAgent, Agent, \
    is_agent, AgentBasedSimulation

try:
    from ray.rllib.env.multi_agent_env import MultiAgentEnv


    def _normalize_info(info):
        """
        RLlib requires each per-agent info value to be a dict. Abmarl simulations
        historically allowed arbitrary payloads, so keep non-dicts under one key.
        """
        if info is None:
            return {}
        if isinstance(info, dict):
            return info
        return {'info': info}


    def _unpack_reset_result(reset_result):
        if isinstance(reset_result, tuple) and len(reset_result) == 2:
            return reset_result
        return reset_result, {}


    def _get_agent_ids(multi_agent_env):
        agent_ids = getattr(multi_agent_env, '_agent_ids', None)
        if agent_ids:
            return set(agent_ids)

        possible_agents = getattr(multi_agent_env, 'possible_agents', None)
        if possible_agents:
            return set(possible_agents)

        agents = getattr(multi_agent_env, 'agents', None)
        if agents:
            return set(agents)

        agent_ids = set()
        for space_attr in ['observation_spaces', 'action_spaces']:
            spaces = getattr(multi_agent_env, space_attr, None)
            if isinstance(spaces, dict):
                agent_ids.update(spaces.keys())

        for space_attr in ['observation_space', 'action_space']:
            space = getattr(multi_agent_env, space_attr, None)
            if isinstance(space, Dict):
                agent_ids.update(space.spaces.keys())

        return agent_ids


    class MultiAgentWrapper(MultiAgentEnv):
        """
        Enable connection between SimulationManager and RLlib Trainer.

        Wraps a SimulationManager and forwards all calls to the manager. This class
        is boilerplate and needed because RLlib checks that the simulation is an instance
        of MultiAgentEnv.

        Attributes:
            sim: The SimulationManager.
        """
        def __init__(self, sim):
            from abmarl.managers import SimulationManager
            assert isinstance(sim, SimulationManager)
            self.sim = sim

            self._agent_ids = set(
                agent.id for agent in self.sim.agents.values()
                if is_agent(agent)
            )
            super().__init__()
            self.agents = list(self._agent_ids)
            self.possible_agents = self.agents.copy()

            self.observation_spaces = {
                agent.id: agent.observation_space
                for agent in self.sim.agents.values()
                if isinstance(agent, ObservingAgent)
            }
            self.action_spaces = {
                agent.id: agent.action_space
                for agent in self.sim.agents.values()
                if isinstance(agent, ActingAgent)
            }
            self.observation_space = Dict(self.observation_spaces)
            self.action_space = Dict(self.action_spaces)
            self._spaces_in_preferred_format = True
            self._obs_space_in_preferred_format = True
            self._action_space_in_preferred_format = True
            self.sim.observation_spaces = self.observation_spaces
            self.sim.action_spaces = self.action_spaces
            self.sim.observation_space = self.observation_space
            self.sim.action_space = self.action_space
            self.sim.possible_agents = self.possible_agents

        @property
        def unwrapped(self):
            """
            Fall through all the wrappers and obtain the original, completely unwrapped simulation.
            """
            try:
                return self.sim.unwrapped
            except AttributeError:
                return self.sim

        @property
        def spec(self):
            """
            Gymnasium sets specs on ``env.unwrapped``. For Abmarl, ``unwrapped``
            returns the wrapped simulation manager, so expose that spec here.
            """
            return getattr(self.sim, 'spec', getattr(self, '_spec', None))

        @spec.setter
        def spec(self, value):
            self._spec = value
            try:
                self.sim.spec = value
            except AttributeError:
                pass

        def reset(self, *, seed=None, options=None):
            """See SimulationManager."""
            reset_kwargs = {}
            if seed is not None:
                reset_kwargs['seed'] = seed
            if options is not None:
                reset_kwargs['options'] = options
            try:
                obs = self.sim.reset(**reset_kwargs)
            except TypeError as exc:
                if 'unexpected keyword' not in str(exc):
                    raise
                obs = self.sim.reset()
            self.agents = self.possible_agents.copy()
            infos = {agent_id: {} for agent_id in obs}
            return obs, infos

        def step(self, actions, *args, **kwargs):
            """See SimulationManager."""
            obs, rewards, dones, infos = self.sim.step(actions)
            terminateds = dict(dones)
            truncateds = {agent_id: False for agent_id in terminateds}
            truncateds['__all__'] = False
            infos = {
                agent_id: _normalize_info(info)
                for agent_id, info in infos.items()
            }
            self.agents = self.possible_agents.copy()
            return obs, rewards, terminateds, truncateds, infos

        def render(self, *args, **kwargs):
            """See SimulationManager."""
            return self.sim.render(*args, **kwargs)

    class MultiAgentABS(AgentBasedSimulation):
        """
        Wraps an RLlib MultiAgentEnv and leverages it for implementing the ABS interface.

        Args:
            multi_agent_env: The MultiAgentEnv to convert to an AgentBasedSimulation.
            null_observation: Optional null observation, should be a dictionary of
                agents mapping to each one's observation space.
            null_action: Optional null action, should be a dictionary of
                agents mapping to each one's action space.
        """
        def __init__(self, multi_agent_env, null_observation=None, null_action=None, **kwargs):
            assert isinstance(multi_agent_env, MultiAgentEnv), \
                "multi_agent_env must be a MultiAgentEnv."
            self._env = multi_agent_env
            if not null_action:
                null_action = {}
            if not null_observation:
                null_observation = {}
            agent_ids = _get_agent_ids(multi_agent_env)
            assert agent_ids, \
                "multi_agent_env must define agent ids or per-agent spaces."
            agents = {
                agent_id: Agent(
                    id=agent_id,
                    observation_space=multi_agent_env.get_observation_space(agent_id),
                    null_observation=null_observation.get(agent_id),
                    action_space=multi_agent_env.get_action_space(agent_id),
                    null_action=null_action.get(agent_id),
                ) for agent_id in agent_ids
            }
            super().__init__(agents=agents, **kwargs)
            # ABS storage
            self._obs = None
            self._reward = None
            self._done = None
            self._info = None

        def reset(self, **kwargs):
            """
            Reset the simulation and store the observation and info.
            """
            self._obs, self._info = _unpack_reset_result(self._env.reset(**kwargs))

        def step(self, action_dict, *args, **kwargs):
            """
            Step the simulation and store the relevant data.

            Args:
                action_dict: The agents' actions. Because this is an AgentBasedSimulation,
                    the action will come in the form of a dictionary mapping the agents'
                    ids to their actions.
            """
            result = self._env.step(
                action_dict, *args, **kwargs
            )
            if len(result) == 5:
                self._obs, self._reward, term, trunc, self._info = result
            elif len(result) == 4:
                self._obs, self._reward, term, self._info = result
                trunc = {}
            else:
                raise ValueError(
                    "MultiAgentEnv.step must return either 4 or 5 values."
                )
            self._done = {**term, **trunc}
            for agent in self._done:
                self._done[agent] = term.get(agent, False) or trunc.get(agent, False)
            if '__all__' not in self._done:
                self._done['__all__'] = all(
                    self._done.get(agent_id, False) for agent_id in self.agents
                )

        def render(self, **kwargs):
            self._env.render(**kwargs)

        def get_obs(self, agent_id, **kwargs):
            """
            Return the stored observation, either from reset or step, whichever was last called.
            """
            return self._obs[agent_id]

        def get_reward(self, agent_id, **kwargs):
            """
            Return the stored reward, either from reset or step, whichever was last called.
            """
            return self._reward[agent_id]

        def get_done(self, agent_id, **kwargs):
            """
            Return the stored done status, either from reset or step, whichever was last called.
            """
            return self._done[agent_id]

        def get_all_done(self, **kwargs):
            """
            Return the stored done status under "__all__".
            """
            return self._done['__all__']

        def get_info(self, agent_id, **kwargs):
            """
            Return the stored info, either from reset or step, whichever was last called.
            """
            return self._info.get(agent_id, {})

    def multi_agent_to_abmarl(multi_agent_env, null_observation=None, null_action=None):
        """
        Convert a MultiAgentEnv to an AgentBasedSimulation.

        Args:
            multi_agent_env: The MultiAgentEnv to be converted.
            null_observation: Optional null observation, should be a dictionary of
                agents mapping to each one's observation space.
            null_action: Optional null action, should be a dictionary of
                agents mapping to each one's action space.
        """
        return MultiAgentABS(
            multi_agent_env,
            null_observation,
            null_action
        )

except ImportError:
    class MultiAgentWrapper:
        """
        Stub for MultiAgentWrapper class, which is not implemented without RLlib.
        """
        def __init__(self, sim):
            raise NotImplementedError(
                "Cannot use MultiAgentWrapper without RLlib. Please install the "
                "RLlib extra with, for example, pip install abmarl[rllib]."
            )

    class MultiAgentABS(AgentBasedSimulation):
        """
        Stub for MultiAgentABS class, which is not implemented without RLlib.
        """
        def __init__(self, sim):
            raise NotImplementedError(
                "Cannot use MultiAgentABS without RLlib. Please install the "
                "RLlib extra with, for example, pip install abmarl[rllib]."
            )

    def multi_agent_to_abmarl(*args, **kwargs):
        """
        Stub for multi_agent_to_abmarl function, which is not implemented without RLlib.
        """
        NotImplementedError(
            "Cannot use multi_agent_to_abmarl without RLlib. Please install the "
            "RLlib extra with, for example, pip install abmarl[rllib]."
        )
