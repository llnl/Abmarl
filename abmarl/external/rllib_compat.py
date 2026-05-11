"""
Compatibility helpers for running Abmarl experiments on current RLlib releases.

Abmarl's public examples historically stored RLlib settings as dictionaries for
``tune.run``. RLlib 2.55 still accepts that workflow, but several names and
registry paths changed. This module keeps those translations in one place.
"""

import copy
import importlib
import warnings
from collections.abc import Mapping


_ALGORITHM_IMPORTS = {
    'APPO': ('ray.rllib.algorithms.appo', 'APPO'),
    'BC': ('ray.rllib.algorithms.bc', 'BC'),
    'CQL': ('ray.rllib.algorithms.cql', 'CQL'),
    'DQN': ('ray.rllib.algorithms.dqn', 'DQN'),
    'DreamerV3': ('ray.rllib.algorithms.dreamerv3', 'DreamerV3'),
    'IMPALA': ('ray.rllib.algorithms.impala', 'IMPALA'),
    'IQL': ('ray.rllib.algorithms.iql', 'IQL'),
    'MARWIL': ('ray.rllib.algorithms.marwil', 'MARWIL'),
    'PPO': ('ray.rllib.algorithms.ppo', 'PPO'),
    'SAC': ('ray.rllib.algorithms.sac', 'SAC'),
}

_DEPRECATED_ALGORITHM_ALIASES = {
    'A2C': 'PPO',
    'A3C': 'PPO',
    'PG': 'PPO',
}

_CONFIG_KEY_RENAMES = {
    'num_workers': 'num_env_runners',
    'num_rollout_workers': 'num_env_runners',
    'num_envs_per_worker': 'num_envs_per_env_runner',
    'create_env_on_driver': 'create_env_on_local_worker',
    'evaluation_num_workers': 'evaluation_num_env_runners',
    'ignore_worker_failures': 'ignore_env_runner_failures',
    'recreate_failed_workers': 'restart_failed_env_runners',
    'num_consecutive_worker_failures_tolerance':
        'num_consecutive_env_runner_failures_tolerance',
    'worker_health_probe_timeout_s': 'env_runner_health_probe_timeout_s',
    'worker_restore_timeout_s': 'env_runner_restore_timeout_s',
    'validate_workers_after_construction':
        'validate_env_runners_after_construction',
}


def resolve_algorithm(run_or_experiment):
    """
    Return an RLlib Algorithm class for a string name.

    We avoid ``ray.tune.registry.get_trainable_cls`` because current RLlib
    registers every algorithm before returning one. That can import optional
    dependencies for algorithms the user did not request.
    """
    if not isinstance(run_or_experiment, str):
        return run_or_experiment

    requested = run_or_experiment
    resolved = _DEPRECATED_ALGORITHM_ALIASES.get(requested, requested)
    if resolved != requested:
        warnings.warn(
            f"RLlib no longer provides '{requested}'. Using '{resolved}' instead.",
            RuntimeWarning
        )

    if resolved in _ALGORITHM_IMPORTS:
        module_name, class_name = _ALGORITHM_IMPORTS[resolved]
        module = importlib.import_module(module_name)
        return getattr(module, class_name)

    try:
        from ray.rllib.algorithms.registry import _get_algorithm_class
        return _get_algorithm_class(resolved)
    except Exception as exc:
        raise ValueError(
            f"Could not resolve RLlib algorithm '{run_or_experiment}'."
        ) from exc


def normalize_algorithm_config(config):
    """
    Translate older RLlib dictionary keys to the names used by current RLlib.
    """
    normalized = copy.copy(config)
    for old_key, new_key in _CONFIG_KEY_RENAMES.items():
        if old_key in normalized and new_key not in normalized:
            normalized[new_key] = normalized[old_key]
        normalized.pop(old_key, None)
    normalized.setdefault('enable_rl_module_and_learner', False)
    normalized.setdefault('enable_env_runner_and_connector_v2', False)
    return normalized


def _get_result_value(result, key):
    """
    Read a Tune result value using either a flattened or nested metric key.
    """
    if key in result:
        return result[key]

    value = result
    for part in key.split('/'):
        if not isinstance(value, Mapping) or part not in value:
            return None
        value = value[part]
    return value


def _stop_value_reached(metric_value, stop_value):
    """
    Match Tune's practical stop-dict behavior for numeric and exact values.
    """
    if metric_value is None:
        return False
    try:
        return metric_value >= stop_value
    except TypeError:
        return metric_value == stop_value


class LegacyEpisodeStopper:
    """
    Preserve the old ``episodes_total`` stop key on RLlib releases that no
    longer report it.
    """
    def __init__(self, episodes_total, stop):
        self.episodes_total = episodes_total
        self.stop = stop
        self._episode_counts = {}
        self._last_iterations = {}

    def __call__(self, trial_id, result):
        if self._episodes_total_reached(trial_id, result):
            return True

        for key, stop_value in self.stop.items():
            if _stop_value_reached(_get_result_value(result, key), stop_value):
                return True
        return False

    def _episodes_total_reached(self, trial_id, result):
        reported_total = _get_result_value(result, 'episodes_total')
        if reported_total is not None:
            return reported_total >= self.episodes_total

        iteration = _get_result_value(result, 'training_iteration')
        episodes_this_iter = (
            _get_result_value(result, 'env_runners/episodes_this_iter')
            or _get_result_value(result, 'episodes_this_iter')
            or 0
        )
        if self._last_iterations.get(trial_id) != iteration:
            self._episode_counts[trial_id] = (
                self._episode_counts.get(trial_id, 0) + episodes_this_iter
            )
            self._last_iterations[trial_id] = iteration

        return self._episode_counts.get(trial_id, 0) >= self.episodes_total


def normalize_tune_stop(stop):
    """
    Translate removed Tune/RLlib stop metrics while preserving user criteria.
    """
    if not isinstance(stop, Mapping) or 'episodes_total' not in stop:
        return stop

    normalized = copy.copy(stop)
    episodes_total = normalized.pop('episodes_total')
    return LegacyEpisodeStopper(episodes_total, normalized)


def prepare_tune_run_kwargs(ray_tune_params):
    """
    Prepare the ``params['ray_tune']`` dictionary for current ``tune.run``.
    """
    run_kwargs = copy.copy(ray_tune_params)
    run_kwargs['run_or_experiment'] = resolve_algorithm(
        run_kwargs['run_or_experiment']
    )
    if 'config' in run_kwargs:
        run_kwargs['config'] = normalize_algorithm_config(run_kwargs['config'])
    if 'stop' in run_kwargs:
        run_kwargs['stop'] = normalize_tune_stop(run_kwargs['stop'])
    return run_kwargs


def build_algorithm(run_or_experiment, config, **kwargs):
    """
    Construct an RLlib Algorithm with normalized configuration.
    """
    algorithm_cls = resolve_algorithm(run_or_experiment)
    return algorithm_cls(config=normalize_algorithm_config(config), **kwargs)


def get_policy_mapping_fn(trainer):
    """
    Return the policy mapping function from old dict configs or AlgorithmConfig.
    """
    config = trainer.config
    if hasattr(config, 'policy_mapping_fn'):
        return config.policy_mapping_fn
    if 'policy_mapping_fn' in config:
        return config['policy_mapping_fn']
    return config['multiagent']['policy_mapping_fn']
