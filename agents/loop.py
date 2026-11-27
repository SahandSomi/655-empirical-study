from __future__ import annotations


def run_episode(env, agent) -> int:
    """Run one episode, passing every transition to the agent.

    Calls ``agent.start(state)`` after ``env.reset()``, then ``agent.step(reward, state)`` for each
    non-terminal transition and ``agent.end(reward)`` for the final one.

    Args:
        env: Environment with ``reset() -> state`` and ``step() -> (state, reward, terminated)``.
        agent: Agent with ``start``, ``step`` and ``end`` (e.g. GradientMC).

    Returns:
        int: Number of steps in the episode.
    """
    agent.start(env.reset())
    steps = 0
    while True:
        state, reward, terminated = env.step()
        steps += 1
        if terminated:
            agent.end(reward)
            return steps
        agent.step(reward, state)
