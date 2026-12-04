"""An in-process stand-in for the ROS graph and executor, with a simulated clock.

rclpy.init() makes a fresh Graph. Nodes register their publishers, subscriptions, timers and services with it.
run_until() fires timers in time order (ties go to the timer created first) and, after every callback, delivers
everything that was published to the subscribers of that topic, in publish order, at the same simulated time.
Each publish is copied once, as a real middleware would serialize it.
"""

import copy
from collections import deque

NANOSECONDS = 1_000_000_000


class Future:
    def __init__(self):
        self._result = None
        self._done = False
        self._callbacks = []

    def done(self):
        return self._done

    def result(self):
        return self._result

    def set_result(self, result):
        self._result = result
        self._done = True
        for callback in self._callbacks:
            callback(self)

    def add_done_callback(self, callback):
        if self._done:
            callback(self)
        else:
            self._callbacks.append(callback)


class Graph:
    def __init__(self):
        self.time_ns = 0
        self.sim_time_ns = 0  # the latest /clock message, for nodes with use_sim_time
        self.nodes = []
        self.publishers = {}  # topic -> list of publishers
        self.subscriptions = {}  # topic -> list of subscriptions
        self.services = {}  # name -> service
        self.timers = []
        self.queue = deque()
        self.parameter_overrides = {}  # node name -> {parameter: value}
        self.logs = []  # (seconds, node name, level, message)
        self.published = {}  # topic -> count, for tests
        self.verbose = False
        self.timer_count = 0

    @property
    def time(self):
        return self.time_ns / NANOSECONDS

    def node(self, name):
        for node in self.nodes:
            if node.get_name() == name:
                return node
        raise KeyError(name)

    def check_types(self, topic):
        types = {
            entry.msg_type
            for entry in self.publishers.get(topic, []) + self.subscriptions.get(topic, [])
        }
        if len(types) > 1:
            names = sorted(t.__module__ + "." + t.__name__ for t in types)
            raise TypeError(f"{topic} is used with different message types: {names}")

    def add_publisher(self, publisher):
        self.publishers.setdefault(publisher.topic_name, []).append(publisher)
        self.check_types(publisher.topic_name)

    def add_subscription(self, subscription):
        self.subscriptions.setdefault(subscription.topic_name, []).append(subscription)
        self.check_types(subscription.topic_name)

    def add_service(self, service):
        if service.srv_name in self.services:
            raise RuntimeError(f"two services named {service.srv_name}")
        self.services[service.srv_name] = service

    def add_timer(self, timer):
        timer.order = self.timer_count
        self.timer_count += 1
        timer.next_ns = self.time_ns + timer.timer_period_ns
        self.timers.append(timer)

    def remove_node(self, node):
        for table in (self.publishers, self.subscriptions):
            for topic in table:
                table[topic] = [entry for entry in table[topic] if entry.node is not node]
        self.services = {
            name: service for name, service in self.services.items() if service.node is not node
        }
        self.timers = [timer for timer in self.timers if timer.node is not node]
        if node in self.nodes:
            self.nodes.remove(node)

    def publish(self, topic, message):
        self.published[topic] = self.published.get(topic, 0) + 1
        if topic == "/clock":
            self.sim_time_ns = message.clock.sec * NANOSECONDS + message.clock.nanosec
        subscriptions = [
            entry for entry in self.subscriptions.get(topic, []) if not entry.destroyed
        ]
        if not subscriptions:
            return
        message = copy.deepcopy(message)
        for subscription in subscriptions:
            self.queue.append(("message", subscription, message))

    def call_async(self, client, request):
        future = Future()
        self.queue.append(("call", client, (request, future)))
        return future

    def call(self, name, request=None):
        """Call a service right away and return its response (for tests)."""
        service = self.services[name]
        if request is None:
            request = service.srv_type.Request()
        response = service.callback(request, service.srv_type.Response())
        self.deliver()
        return response

    def deliver(self):
        while self.queue:
            kind, target, payload = self.queue.popleft()
            if kind == "message":
                if not target.destroyed:
                    target.callback(payload)
            else:
                request, future = payload
                service = self.services.get(target.srv_name)
                if service is not None:
                    future.set_result(service.callback(request, service.srv_type.Response()))

    def next_timer(self):
        best = None
        for timer in self.timers:
            if timer.canceled:
                continue
            if best is None or (timer.next_ns, timer.order) < (best.next_ns, best.order):
                best = timer
        return best

    def run_until(self, seconds, stop=None):
        """Fire every timer due up to `seconds` of simulated time. Returns True if stop() ended it early."""
        end_ns = round(seconds * NANOSECONDS)
        self.deliver()
        while True:
            timer = self.next_timer()
            if timer is None or timer.next_ns > end_ns:
                break
            self.time_ns = timer.next_ns
            timer.next_ns += timer.timer_period_ns
            timer.callback()
            self.deliver()
            if stop is not None and stop():
                return True
        self.time_ns = max(self.time_ns, end_ns)
        return False

    def run_for(self, seconds, stop=None):
        return self.run_until(self.time + seconds, stop)

    def log(self, node_name, level, message):
        self.logs.append((self.time, node_name, level, message))
        if self.verbose:
            print(f"[{level}] [{self.time:8.3f}] [{node_name}]: {message}")

    def messages(self, node_name=None, level=None):
        return [
            entry[3]
            for entry in self.logs
            if (node_name is None or entry[1] == node_name) and (level is None or entry[2] == level)
        ]


current = None


def reset():
    global current
    current = Graph()
    return current


def graph():
    if current is None:
        raise RuntimeError("rclpy.init() has not been called")
    return current
