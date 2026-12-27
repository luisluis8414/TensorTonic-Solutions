def value_iteration_step(values: list, transitions: list, rewards: list, gamma: float) -> list[float]:
    """
    Returns one updated floating-point value for every state.
    """
    values_new = []
    for s in range(len(values)):
        q_values = []
        for a in range(len(rewards[0])):
            reward = rewards[s][a]
            expected_value = 0
            for s_next in range(len(values)):
                expected_value += transitions[s][a][s_next] * values[s_next]
            q_values.append(reward + expected_value * gamma)
        values_new.append(max(q_values))
    return values_new