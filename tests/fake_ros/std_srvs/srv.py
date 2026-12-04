from fake_message import Message


class Trigger:
    class Request(Message):
        _fields = {}

    class Response(Message):
        _fields = {"success": "bool", "message": "string"}


class SetBool:
    class Request(Message):
        _fields = {"data": "bool"}

    class Response(Message):
        _fields = {"success": "bool", "message": "string"}


class Empty:
    class Request(Message):
        _fields = {}

    class Response(Message):
        _fields = {}
