"""Offline regression tests for the map-wise continuous navigation pipeline."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import train_velocity as job
from velocity_nav import VelocityEnv, budget, command, invalid_planar, lidar_depth
from settings_folder import settings


class NavigationTests(unittest.TestCase):
    def test_action_and_clearance(self):
        depth = np.full((4, 112, 112), 255., dtype=np.float32)
        state = np.zeros(9)
        state[0] = 20 / settings.inform_pos_scale
        self.assertAlmostEqual(command((depth, state), [0, 0, 0])[0], 3.4, places=5)
        depth.fill(255 / settings.depth_max)
        self.assertTrue(invalid_planar(depth[-1]))
        self.assertEqual(command((depth, state), [1, 1, 1])[0], 0.)

    def test_lidar(self):
        client = Mock()
        client.getLidarData.side_effect = [
            SimpleNamespace(time_stamp=0, point_cloud=[]),
            SimpleNamespace(time_stamp=1, point_cloud=[5, 0, 0.3, 2, 0, 0.3, -1, 0, 0])]
        depth = lidar_depth(SimpleNamespace(client=client, vehicle="drone", depth_size=32))
        self.assertAlmostEqual(depth[16, 16] * settings.depth_max / 255, 2., places=4)

    def test_budget_and_curriculum(self):
        route = dict(name="route", start=[0, 0, 0], goal=[100, 0, -20], path=210.)
        with patch("numpy.random.rand", return_value=.5):
            local, primary = job.sample_route([route], 0)
            full, _ = job.sample_route([route], 4)
        self.assertTrue(primary)
        self.assertAlmostEqual(np.linalg.norm(local["goal"]), 18)
        self.assertGreater(budget(full), budget(local))
        self.assertEqual(full["goal"], [100, 0, -20])

    def test_collision_precedes_arrival(self):
        env = Mock()
        env.scene.arrive_radius = 2.
        env.scene.out_of_bounds.return_value = False
        env.airgym.client.simGetCollisionInfo.return_value.time_stamp = 10
        env.airgym.distance_to_goal.side_effect = [5., 1.]
        env.airgym.drone_pos.return_value = np.zeros(3)
        env.airgym.read_depth.return_value = np.full((112, 112), 255.)
        env.reset.return_value = [np.full((4, 112, 112), 255.), np.zeros(9)]
        env._inform.return_value = np.zeros(9)
        wrapper = VelocityEnv(env, max_steps=1)
        wrapper.reset({}, 0)
        env.airgym.client.simGetCollisionInfo.return_value.time_stamp = 11
        _, reward, done, info = wrapper.step([1, 0, 0])
        self.assertTrue(done)
        self.assertLess(reward, 0.)
        self.assertEqual(info["outcome"], "collision")

    def test_resume_and_teacher(self):
        import torch
        from gym.spaces import Box
        from velocity_sac import VelocitySAC
        from vla_nav.simulation import load_teacher, teacher_action

        shape = (4, 112, 112)
        env = SimpleNamespace(observation_space=Box(0, 255, shape),
                              action_space=Box(-1., 1., (3,)))
        agent = VelocitySAC(env, torch.device("cpu"), capacity=8)
        obs = [np.full(shape, 255., dtype=np.float32), np.zeros(9, np.float32)]
        for i in range(10):
            agent.replay.store(obs, np.zeros(3), i, obs, False)
        agent.update(4)
        with TemporaryDirectory() as work:
            path = Path(work) / "resume.pt"
            agent.save(path, {"steps": 10})
            residual, _ = agent.act(obs)
            metrics = agent.update(4)
            other = VelocitySAC(env, torch.device("cpu"), capacity=8)
            self.assertEqual(other.restore(path), {"steps": 10})
            np.testing.assert_allclose(other.act(obs)[0], residual)
            self.assertEqual(other.replay.ptr, 2)
            self.assertEqual(other.replay.size, 8)
            self.assertEqual(other.update(4), metrics)
            actor_path = Path(work) / "actor.pt"
            other.export(actor_path, "scene", 10)
            teacher = load_teacher(actor_path, "cpu")
            np.testing.assert_allclose(teacher_action(teacher, obs, "cpu"),
                                       other.act(obs, deterministic=True)[1])

    def test_validation(self):
        for number, wins, attempts, passed in [(1, 11, 20, False), (1, 12, 100, False),
                                               (5, 0, 100, False), (1, 90, 100, False),
                                               (1, 91, 100, True)]:
            with self.subTest(wins=wins), TemporaryDirectory() as work:
                plan = dict(scene="scene", validation=list(range(100)))
                def flight(env, agent, i):
                    return dict(outcome="success" if i < wins else "collision")
                with patch.object(job, "rollout", flight):
                    job.evaluate(None, Mock(), plan, Path(work), number, 20000)
                score = job.read(Path(work) / "best.json")
                self.assertEqual((score["attempts"], score["passed"]), (attempts, passed))


if __name__ == "__main__":
    unittest.main()
