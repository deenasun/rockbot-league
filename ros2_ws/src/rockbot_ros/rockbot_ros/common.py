import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

from rockbot_core.config import limits_from_config, load_config


class ConfiguredNode(Node):
    def __init__(self, name):
        super().__init__(name)
        path = self.declare_parameter("config_path", "").value
        if not path:
            raise ValueError("pass an absolute field YAML via config_path (or launch config:=...)")
        self.config_path = path
        self.cfg = load_config(path)
        self.limits = limits_from_config(self.cfg)


def run(node_type, args=None):
    # Keep ROS running while Ctrl-C cleanup happens, so stop() can still send a zero-speed command.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = node_type()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            if hasattr(node, "stop"):
                node.stop()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
