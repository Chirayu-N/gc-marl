from brax import base
from brax.envs.base import State
import jax
from jax import numpy as jp
from jaxmarl.environments.mpe import simple

class SimpleMPE():
    def __init__(self):
        self.env = simple.SimpleMPE()
        self.state_seq = []
        # n_frames = 5
        # kwargs["n_frames"] = kwargs.get("n_frames", n_frames)

    def reset(self, rng: jax.Array) -> State:
        """Resets the environment to an initial state."""
        # Reset the internal MPE environment
        obs, state = self.env.reset()

        # save state
        self.state_seq.append(state)

        reward, done = 0, 0
        metrics = {}
        info = {"seed": 0}

        state = State(None, obs, reward, done, metrics)
        state.info.update(info)
        return state


    def step(self, state: State, action: jax.Array) -> State:
        """Run one timestep of the environment's dynamics."""

        # Iterate random keys and sample actions
        key, key_s, key_a = jax.random.split(key, 3)
        key_a = jax.random.split(key_a, self.env.num_agents)
        actions = {agent: action for i, agent in enumerate(self.env.agents)}
        
        # step internal environment
        obs, mpe_state, rewards, dones, infos = env.step(key_s, self.state_seq[-1], actions)

        # append state
        self.state_seq.append(mpe_state)

        # convert obs into a jax array
        obs = jp.array(list(obs.values()))[0]

        
        if "steps" in state.info.keys():
            seed = state.info["seed"] + jp.where(state.info["steps"], 0, 1)
        else:
            seed = state.info["seed"]
        
        info = {"seed": seed}
        state.info.update(info)

        return state.replace(
            pipeline_state=mpe_state, obs=obs, reward=rewards[0], done=dones[0]
        )

    def _get_obs(self, pipeline_state: base.State) -> jax.Array:
        """Observe MPE state"""
        # get observation dictionary for all agents
        states = self.env.get_obs(state)
        
        # convert into jax Array
        obs = jp.array(list(states.values()))
        return obs

    # def _random_target(self, rng: jax.Array) -> Tuple[jax.Array, jax.Array]:
    #     """Returns a target location in a random circle slightly above xy plane."""
    #     rng, rng1, rng2 = jax.random.split(rng, 3)
    #     dist = 10
    #     ang = jp.pi * 2.0 * jax.random.uniform(rng2)
    #     target_x = dist * jp.cos(ang)
    #     target_y = dist * jp.sin(ang)
    #     return rng, jp.array([target_x, target_y])