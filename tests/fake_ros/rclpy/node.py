import fake_executor

from rclpy.clock import Clock
from rclpy.parameter import Parameter


class Publisher:
    def __init__(self, node, msg_type, topic_name):
        self.node = node
        self.msg_type = msg_type
        self.topic_name = topic_name

    def publish(self, msg):
        if not isinstance(msg, self.msg_type):
            raise TypeError(
                f"{self.topic_name} expects {self.msg_type.__name__}, got {type(msg).__name__}"
            )
        fake_executor.graph().publish(self.topic_name, msg)

    def get_subscription_count(self):
        return len(fake_executor.graph().subscriptions.get(self.topic_name, []))


class Subscription:
    def __init__(self, node, msg_type, topic_name, callback):
        self.node = node
        self.msg_type = msg_type
        self.topic_name = topic_name
        self.callback = callback
        self.destroyed = False


class Timer:
    def __init__(self, node, period_seconds, callback):
        self.node = node
        self.timer_period_ns = round(period_seconds * 1e9)
        self.callback = callback
        self.canceled = False
        self.next_ns = 0
        self.order = 0

    def cancel(self):
        self.canceled = True

    def is_canceled(self):
        return self.canceled

    def reset(self):
        self.canceled = False
        self.next_ns = fake_executor.graph().time_ns + self.timer_period_ns


class Service:
    def __init__(self, node, srv_type, srv_name, callback):
        self.node = node
        self.srv_type = srv_type
        self.srv_name = srv_name
        self.callback = callback


class Client:
    def __init__(self, node, srv_type, srv_name):
        self.node = node
        self.srv_type = srv_type
        self.srv_name = srv_name

    def service_is_ready(self):
        return self.srv_name in fake_executor.graph().services

    def wait_for_service(self, timeout_sec=None):
        return self.service_is_ready()

    def call_async(self, request):
        return fake_executor.graph().call_async(self, request)


class Logger:
    def __init__(self, name):
        self.name = name

    def debug(self, message, **kwargs):
        fake_executor.graph().log(self.name, "DEBUG", message)

    def info(self, message, **kwargs):
        fake_executor.graph().log(self.name, "INFO", message)

    def warn(self, message, **kwargs):
        fake_executor.graph().log(self.name, "WARN", message)

    warning = warn

    def error(self, message, **kwargs):
        fake_executor.graph().log(self.name, "ERROR", message)

    def fatal(self, message, **kwargs):
        fake_executor.graph().log(self.name, "FATAL", message)


def parameter_type(value):
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "double"
    if isinstance(value, str):
        return "string"
    return type(value).__name__


class Node:
    def __init__(self, node_name, *, namespace=None, **kwargs):
        self._name = node_name
        self._namespace = "/" + (namespace or "").strip("/")
        self._parameters = {}
        self._logger = Logger(node_name)
        self._clock = Clock(self)
        self._graph = fake_executor.graph()
        self._graph.nodes.append(self)
        self.declare_parameter("use_sim_time", False)

    def get_name(self):
        return self._name

    def get_namespace(self):
        return self._namespace

    def resolve(self, name):
        if name.startswith("/"):
            return name
        if name.startswith("~/"):
            return self._namespace.rstrip("/") + "/" + self._name + name[1:]
        return self._namespace.rstrip("/") + "/" + name

    def declare_parameter(self, name, value=None, descriptor=None, ignore_override=False):
        overrides = self._graph.parameter_overrides.get(self._name, {})
        if name in overrides and not ignore_override:
            override = overrides[name]
            if value is not None and parameter_type(override) != parameter_type(value):
                raise TypeError(
                    f"Trying to set parameter '{name}' to '{override}' of type "
                    f"'{parameter_type(override)}', expecting type '{parameter_type(value)}'"
                )
            value = override
        self._parameters[name] = Parameter(name, value=value)
        return self._parameters[name]

    def has_parameter(self, name):
        return name in self._parameters

    def get_parameter(self, name):
        if name not in self._parameters:
            raise KeyError(f"parameter '{name}' is not declared")
        return self._parameters[name]

    def set_parameters(self, parameters):
        for parameter in parameters:
            old = self.get_parameter(parameter.name).value
            if old is not None and parameter_type(old) != parameter_type(parameter.value):
                raise TypeError(f"parameter '{parameter.name}' is {parameter_type(old)}")
            self._parameters[parameter.name] = Parameter(parameter.name, value=parameter.value)

    def get_logger(self):
        return self._logger

    def get_clock(self):
        return self._clock

    def create_publisher(self, msg_type, topic, qos_profile, **kwargs):
        publisher = Publisher(self, msg_type, self.resolve(topic))
        self._graph.add_publisher(publisher)
        return publisher

    def create_subscription(self, msg_type, topic, callback, qos_profile, **kwargs):
        subscription = Subscription(self, msg_type, self.resolve(topic), callback)
        self._graph.add_subscription(subscription)
        return subscription

    def create_timer(self, timer_period_sec, callback, **kwargs):
        timer = Timer(self, timer_period_sec, callback)
        self._graph.add_timer(timer)
        return timer

    def create_service(self, srv_type, srv_name, callback, **kwargs):
        service = Service(self, srv_type, self.resolve(srv_name), callback)
        self._graph.add_service(service)
        return service

    def create_client(self, srv_type, srv_name, **kwargs):
        return Client(self, srv_type, self.resolve(srv_name))

    def destroy_subscription(self, subscription):
        subscription.destroyed = True
        return True

    def destroy_timer(self, timer):
        timer.cancel()
        return True

    def count_subscribers(self, topic):
        return len(self._graph.subscriptions.get(self.resolve(topic), []))

    def count_publishers(self, topic):
        return len(self._graph.publishers.get(self.resolve(topic), []))

    def destroy_node(self):
        self._graph.remove_node(self)
        return True
