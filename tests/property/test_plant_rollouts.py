import numpy as np

from safefilter.sim import DelayFIFO, RacingPlant, RacingSensors


def test_100_seeded_plant_rollouts_stay_finite(rng: np.random.Generator) -> None:
    plant = RacingPlant()
    for rollout in range(100):
        speed = rng.uniform(-0.01, 0.01) if rollout % 2 == 0 else rng.uniform(1.2, 45.0)
        state = np.array([0.0, 0.0, 0.0, speed, rng.uniform(-1, 1), rng.uniform(-1, 1), 0.0])
        delay_ticks = (rollout % 4) * 10
        commands = DelayFIFO(np.zeros(2), delay_ticks=delay_ticks, jitter_ticks=4, seed=rollout)
        sensors = RacingSensors(state, seed=rollout, delay_ticks=delay_ticks)
        for command in rng.uniform([-15_000, -0.5], [15_000, 0.5], size=(20, 2)):
            for _ in range(10):
                state = plant.step(state, commands.push(command))
                assert np.isfinite(state).all(), rollout
                assert np.isfinite(sensors.sample(state)).all(), rollout
