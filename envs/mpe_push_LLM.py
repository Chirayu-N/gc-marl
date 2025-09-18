from typing import Tuple
from brax import base
from brax.envs.base import State, Env
import jax
from jax import numpy as jp
from jaxmarl.environments.mpe import simple_push

NUM_GOOD_AGENTS = 2
NUM_ADV_AGENTS = 2

class PushMPEMARL(Env):
    def __init__(self):
        """
        Initialize the Push MPE environment wrapper.
        
        Args:
            num_good_agents: Number of good agents (min 1)
            num_adversaries: Number of adversary agents (min 1)
        """
        assert NUM_GOOD_AGENTS >= 1, "Must have at least 1 good agent"
        assert NUM_ADV_AGENTS >= 1, "Must have at least 1 adversary agent"
        
        self.env = simple_push.SimplePushMPE(
            num_good_agents=NUM_GOOD_AGENTS,
            num_adversaries=NUM_ADV_AGENTS,
            num_landmarks=2,
            action_type="Continuous"
        )
        
        self.num_agents = NUM_GOOD_AGENTS + NUM_ADV_AGENTS
        self.num_good_agents = NUM_GOOD_AGENTS
        self.num_adversaries = NUM_ADV_AGENTS

    def get_obs(self, state, obs, targets):
        """Create observation for each agent including their target goal state"""
        
        def create_adversary_obs(ob, target):
            # Extract relevant features for adversary agents
            # Include velocity (2), landmark positions relative to agent (4),
            # and target position (2)
            return jp.concatenate((
                ob[:2],  # agent velocity
                ob[2:10],  # landmark positions relative to agent (2 landmarks * 2 coords)
                target  # target position
            ))
            
        def create_good_obs(ob, target):
            # Extract relevant features for good agents
            # Include velocity (2), landmark positions relative to agent (4),
            # target position (2)
            return jp.concatenate((
                ob[:2],  # agent velocity
                ob[2:10],  # landmark positions relative to agent (2 landmarks * 2 coords)
                target  # target position
            ))

        # Process observations based on agent type
        processed_obs = []
        for i, (ob, target) in enumerate(zip(obs.values(), targets.values())):
            if i < self.num_adversaries:
                processed_obs.append(create_adversary_obs(ob, target))
            else:
                processed_obs.append(create_good_obs(ob, target))
                
        return jp.stack(processed_obs)

    @property
    def observation_size(self) -> int:
        return 8  # vel(2) + landmark_pos(4) + target(2)

    @property
    def action_size(self) -> int:
        return 5  # 5D continuous actions from SimplePushMPE

    @property
    def backend(self) -> str:
        raise Exception("This environment does not use a brax backend")
        return "There is no backend!!!"

    def reset(self, rng: jax.Array) -> State:
        """Reset the environment"""
        key1, key2, key3 = jax.random.split(rng, 3)
        
        # Generate targets for each agent
        targets = self._random_target(key1)
        
        # Reset the internal MPE environment
        obs, state = self.env.reset(key2)
        
        reward, done, zero = jp.zeros(3)
        metrics = {
            "dist": zero,
            "success": zero
        }
        info = {"seed": 0, "mpe_key": key3, "mpe_target": targets}
        
        state = State(
            state,
            self.get_obs(state, obs, targets),
            reward,
            done,
            metrics
        )
        state.info.update(info)
        return state

    def step(self, state: State, action: jax.Array) -> State:
        """Step the environment"""
        key, key_s = jax.random.split(state.info["mpe_key"], 2)
        
        # Convert flat action array to dict for environment
        actions = {f"agent_{i}": action[i] for i in range(self.num_agents)}
        
        # Step internal environment
        obs, mpe_state, rewards, dones, infos = self.env.step(
            key_s, 
            state.pipeline_state,
            actions
        )
        
        # Process obs into our format
        obs = self.get_obs(mpe_state, obs, state.info["mpe_target"])
        
        # Update seed info
        if "steps" in state.info.keys():
            seed = state.info["seed"] + jp.where(state.info["steps"], 0, 1)
        else:
            seed = state.info["seed"]
        info = {"seed": seed, "mpe_key": key}
        state.info.update(info)
        
        # Use first agent's done as global done signal
        done = list(dones.values())[0].astype(jp.float32)
        
        return state.replace(
            pipeline_state=mpe_state,
            obs=obs,
            reward=jp.zeros(()),  # Zero reward since we use goal states
            done=done
        )

    def _random_target(self, rng: jax.Array) -> Tuple[jax.Array, jax.Array]:
        """Generate random targets for each agent.
        Adversaries target same landmark as good agents but offset to block."""
        keys = jax.random.split(rng, self.num_agents)
        
        # Sample target landmark index (0 or 1)
        target_idx = jax.random.randint(keys[0], (), 0, 2)
        
        # Base target position from landmark
        base_pos = self.env.p_pos[self.num_agents + target_idx]
        
        targets = {}
        
        # Generate targets - adversaries aim to reach same landmark
        # while good agents try to reach target landmark
        for i in range(self.num_agents):
            if i < self.num_adversaries:
                # Adversaries target same position to block
                targets[f"agent_{i}"] = base_pos
            else:
                # Good agents target the landmark position
                targets[f"agent_{i}"] = base_pos
                
        return targets