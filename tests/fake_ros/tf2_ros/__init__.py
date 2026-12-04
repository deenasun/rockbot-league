class TransformException(Exception):
    pass


class Buffer:
    def lookup_transform(self, *args):
        raise TransformException("test has no transform")


class TransformListener:
    def __init__(self, *args):
        pass
