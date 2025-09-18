from typing import Dict, Tuple
import jax
import jax.numpy as jnp
import chex
from brax import envs
from jaxmarl.environments.mabrax.mabrax_env import MABraxEnv
from functools import partial

class GoalConditionedEnv(MABraxEnv):
    """Goal-conditioned version of MABraxEnv with sparse rewards."""
    
    def __init__(
        self,
        env_name: str,
        goal_pos: Tuple[float, float, float] = (5.0, 0.0, 0.0),
        threshold: float = 0.5,
        **kwargs
    ):
        """
        Args:
            env_name: Name of the base environment
            goal_pos: Target (x,y,z) coordinate to reach
            threshold: Distance threshold to consider goal reached
            **kwargs: Additional arguments passed to MABraxEnv
        """
        super().__init__(env_name, **kwargs)
        self.goal_pos = jnp.array(goal_pos)
        self.threshold = threshold

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self,
        key: chex.PRNGKey,
        state: envs.State,
        actions: Dict[str, chex.Array],
    ) -> Tuple[Dict[str, chex.Array], envs.State, Dict[str, float], Dict[str, bool], Dict]:
        # Get next state from parent class
        global_action = self.map_agents_to_global_action(actions)
        next_state = self.env.step(state, global_action)
        
        # Extract agent position from state
        agent_pos = next_state.pipeline_state.q[:3]
        
        # Calculate distance to goal
        distance = jnp.linalg.norm(agent_pos - self.goal_pos)
        
        # Sparse reward: 1.0 if within threshold, 0.0 otherwise
        sparse_reward = jnp.where(distance < self.threshold, 1.0, 0.0)
        
        # Update reward in state
        next_state = next_state.replace(reward=sparse_reward)
        
        # Create observation and reward dictionaries
        observations = self.get_obs(next_state)
        rewards = {agent: sparse_reward for agent in self.agents}
        rewards["__all__"] = sparse_reward
        dones = {agent: next_state.done.astype(jnp.bool_) for agent in self.agents}
        dones["__all__"] = next_state.done.astype(jnp.bool_)
        
        return observations, next_state, rewards, dones, next_state.info

# Example usage for different environments
class GoalAnt(GoalConditionedEnv):
    def __init__(self, goal_pos=(5.0, 0.0, 0.0), threshold=0.5, **kwargs):
        super().__init__("ant_4x2", goal_pos=goal_pos, threshold=threshold, **kwargs)

class GoalHalfCheetah(GoalConditionedEnv):
    def __init__(self, goal_pos=(5.0, 0.0, 0.0), threshold=0.5, **kwargs):
        super().__init__("halfcheetah_6x1", goal_pos=goal_pos, threshold=threshold, **kwargs)

class GoalHumanoid(GoalConditionedEnv):
    def __init__(self, goal_pos=(5.0, 0.0, 0.0), threshold=0.5, **kwargs):
        super().__init__("humanoid_9|8", goal_pos=goal_pos, threshold=threshold, **kwargs)