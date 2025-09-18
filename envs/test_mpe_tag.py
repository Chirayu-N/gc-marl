# Sanity Checks for MPE_Tag Environment
import jax
import jax.numpy as jp
from mpe_tag import MPETagCoop

from mpe_tag import MPETagCoop

env = MPETagCoop()
rng_key = jax.random.PRNGKey(0)

# test initialization
assert(env.observation_size == 4 + 2*2 + 2*(4-1) + 2*1 + 2)
assert(env.action_size == 5)

# test reset
state = env.reset(rng_key)

# Check state attributes
assert hasattr(state, 'pipeline_state'), "Missing pipeline_state"
assert hasattr(state, 'obs'), "Missing obs"
assert hasattr(state, 'reward'), "Missing reward"
assert hasattr(state, 'done'), "Missing done"
assert hasattr(state, 'metrics'), "Missing metrics"
assert hasattr(state, 'info'), "Missing info"

# Check observation shape
expected_obs_shape = (3, env.observation_size)  # NUM_ADV agents
assert state.obs.shape == expected_obs_shape, f"Wrong observation shape: {state.obs.shape} vs {expected_obs_shape}"

# Check metrics
expected_metrics = {
    'reward_forward', 'reward_survive', 'reward_ctrl', 'reward_contact',
    'x_position', 'y_position', 'distance_from_origin', 'x_velocity',
    'y_velocity', 'forward_reward', 'dist', 'success', 'success_easy'
}
assert set(state.metrics.keys()) == expected_metrics, "Missing or extra metrics"

# Check info
assert 'seed' in state.info, "Missing seed in info"
assert 'mpe_key' in state.info, "Missing mpe_key in info"
assert 'mpe_target' in state.info, "Missing mpe_target in info"

# Test step
action = jp.zeros((3, 5))  # 3 adversary agents, 5 action dimensions
next_state = env.step(state, action)

# Check next state structure
assert hasattr(next_state, 'pipeline_state'), "Missing pipeline_state after step"
assert hasattr(next_state, 'obs'), "Missing obs after step"
assert hasattr(next_state, 'reward'), "Missing reward after step"
assert hasattr(next_state, 'done'), "Missing done after step"

# Check observation shape consistency
assert next_state.obs.shape == state.obs.shape, "Observation shape changed after step"

# Verify done is float32
assert next_state.done.dtype == jp.float32, "Done flag is not float32"

# Test good agents policy
good_actions = env.good_agents_policy(state.pipeline_state)

# Check number of good agents
assert len(good_actions) == 1, "Wrong number of good agents"  # NUM_GOOD = 1

# Check action properties
for agent, agent_action in good_actions.items():
    assert jp.all(agent_action >= 0), f"Action contains negative values: {agent_action}"
    assert jp.all(agent_action <= 1), f"Action contains values > 1: {agent_action}"
    assert agent_action.shape == (5,), f"Wrong action shape: {agent_action.shape}"

# Test get_obs
dummy_obs = {
    agent: jp.zeros(env.observation_size) 
    for agent in env.env.agents
}

processed_obs = env.get_obs(state.pipeline_state, dummy_obs)

# Check observation properties
expected_shape = (3, env.observation_size)  # NUM_ADV agents
assert processed_obs.shape == expected_shape, f"Wrong processed obs shape: {processed_obs.shape}"
assert processed_obs.shape[1] == dummy_obs[list(dummy_obs.keys())[0]].shape[0] + 2, "Wrong number of features in processed obs"

# Test episode termination
max_steps = 100
state = env.reset(rng_key)

for step in range(max_steps):
    action = jp.zeros((3, 5))  # dummy action
    state = env.step(state, action)
    if state.done:
        break

assert state.done or step == max_steps - 1, "Episode didn't terminate properly"

print("All tests passed!")