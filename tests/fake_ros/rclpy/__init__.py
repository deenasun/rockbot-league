"""Fake rclpy: just what the rockbot nodes call, backed by fake_executor's simulated graph."""

import fake_executor

_initialized = False


def init(args=None, context=None):
    global _initialized
    fake_executor.reset()
    _initialized = True


def ok(context=None):
    return _initialized


def shutdown(context=None):
    global _initialized
    _initialized = False


def spin(node, executor=None):
    """Runs the graph until its spin_until time (set by a test), or just delivers what is pending."""
    graph = fake_executor.graph()
    graph.run_until(getattr(graph, "spin_until", graph.time))


def spin_once(node, executor=None, timeout_sec=None):
    graph = fake_executor.graph()
    graph.run_for(timeout_sec or 0.0)


def get_graph():
    return fake_executor.graph()
