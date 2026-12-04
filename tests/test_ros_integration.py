"""sim_node, planner_node, feasibility_node, tracker_node and referee_node together on the fake executor, against
rockbot.runner.run_episode with the same scripted planner on the same scene and seed."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests" / "fake_ros"), str(ROOT / "ros2_ws" / "src" / "rockbot_ros")]

import rclpy  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402

from rockbot.field import EPISODE_TIME, POST_GOAL_TIME  # noqa: E402
from rockbot.planners.scripted import ScriptedPlanner  # noqa: E402
from rockbot.runner import run_episode  # noqa: E402
from rockbot.sim.world import World  # noqa: E402
from rockbot_ros.feasibility_node import FeasibilityNode  # noqa: E402
from rockbot_ros.planner_node import PlannerNode  # noqa: E402
from rockbot_ros.referee_node import RefereeNode  # noqa: E402
from rockbot_ros.sim_node import SimNode  # noqa: E402
from rockbot_ros.tracker_node import TrackerNode  # noqa: E402


def start_nodes(scene, seed, use_scan, noise, reset_sim=False):
    rclpy.init()
    graph = rclpy.get_graph()
    # as in sim.launch.py, every node but the sim runs on the sim's /clock
    graph.parameter_overrides = {
        "sim_node": {"scene": scene, "seed": seed, "noise": noise, "overhead_rate": 0.0, "onboard_rate": 0.0},
        "planner_node": {"planner": "scripted", "seed": seed, "use_sim_time": True},
        "feasibility_node": {"use_scan": use_scan, "use_sim_time": True},
        "tracker_node": {"use_sim_time": True},
        "referee_node": {"reset_sim": reset_sim, "use_sim_time": True},
    }
    # the sim first: at equal times the fake executor fires timers in creation order, so each control tick the
    # state goes out before the tracker computes its command, as in Pilot.act
    nodes = {"sim": SimNode(), "planner": PlannerNode(), "feasibility": FeasibilityNode(), "tracker": TrackerNode(),
             "referee": RefereeNode()}
    return graph, nodes


def stop_nodes(nodes):
    nodes["sim"].world.close()
    rclpy.shutdown()


def ros_episode(scene, seed, use_scan=False, noise=False):
    graph, nodes = start_nodes(scene, seed, use_scan, noise)
    referee = nodes["referee"]
    graph.run_until(EPISODE_TIME + POST_GOAL_TIME + 1.0, stop=lambda: referee.outcome is not None)
    result = {
        "success": referee.outcome == "goal",
        "score_time": referee.goal_time,
        "side": nodes["planner"].planner.side,
        "plans": nodes["planner"].plans,
        "cuts": nodes["feasibility"].cuts,
        "log": graph.messages("referee_node"),
    }
    stop_nodes(nodes)
    return result


def reference_episode(scene, seed):
    world = World(scene=scene, seed=seed, cameras=())
    result = run_episode(world, ScriptedPlanner())
    world.close()
    return result


@pytest.mark.parametrize("scene", ["kickoff", "wrong_side"])
def test_nodes_score_like_run_episode(scene):
    reference = reference_episode(scene, 0)
    ros = ros_episode(scene, 0)
    print(f"{scene}: run_episode {reference['score_time']:.2f} s, nodes {ros['score_time']:.2f} s, "
          f"side {reference['side']} / {ros['side']}, plans {reference['plans']} / {ros['plans']}")
    assert reference["success"] and ros["success"]
    assert abs(ros["score_time"] - reference["score_time"]) <= 0.25
    assert ros["side"] == reference["side"]
    assert abs(ros["plans"] - reference["plans"]) <= 2
    assert ros["cuts"] == reference["feasibility_cuts"]
    assert ros["log"][-1].startswith("trial 1: goal in")


def test_scores_with_tracker_noise_and_lidar():
    ros = ros_episode("kickoff", 0, use_scan=True, noise=True)
    assert ros["success"]
    assert ros["score_time"] < EPISODE_TIME


def test_referee_resets_the_sim_and_counts_trials():
    graph, nodes = start_nodes("kickoff", 0, use_scan=True, noise=False, reset_sim=True)
    referee = nodes["referee"]
    graph.run_until(EPISODE_TIME, stop=lambda: referee.outcome is not None)
    assert referee.outcome == "goal"
    nodes["sim"].set_parameters([Parameter("seed", value=1)])
    response = graph.call("/referee/reset")
    assert response.success and response.message == "trial 2"
    graph.run_for(1.0)
    assert nodes["sim"].world.seed == 1 and not nodes["sim"].world.scored()
    graph.run_for(EPISODE_TIME, stop=lambda: referee.outcome is not None)
    lines = graph.messages("referee_node")
    assert [line.split(":")[0] for line in lines if line.startswith("trial")] == ["trial 1", "trial 2"]
    assert referee.outcome == "goal" and lines[-1].endswith("(2/2 scored)")
    stop_nodes(nodes)
