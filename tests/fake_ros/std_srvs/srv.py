from typing import ClassVar

from fake_message import Message


class Trigger:
    class Request(Message):
        _fields: ClassVar[dict] = {}

    class Response(Message):
        _fields: ClassVar[dict] = {"success": "bool", "message": "string"}


class SetBool:
    class Request(Message):
        _fields: ClassVar[dict] = {"data": "bool"}

    class Response(Message):
        _fields: ClassVar[dict] = {"success": "bool", "message": "string"}


class Empty:
    class Request(Message):
        _fields: ClassVar[dict] = {}

    class Response(Message):
        _fields: ClassVar[dict] = {}
