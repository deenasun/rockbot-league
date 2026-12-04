import cv2
import numpy as np
from sensor_msgs.msg import Image

CHANNELS = {"rgb8": 3, "bgr8": 3, "mono8": 1}


class CvBridgeError(TypeError):
    pass


class CvBridge:
    def cv2_to_imgmsg(self, cvim, encoding="passthrough", header=None):
        image = np.ascontiguousarray(cvim)
        if image.dtype != np.uint8:
            raise CvBridgeError(f"only uint8 images are faked, got {image.dtype}")
        channels = 1 if image.ndim == 2 else image.shape[2]
        if encoding == "passthrough":
            encoding = "mono8" if channels == 1 else "bgr8"
        if CHANNELS.get(encoding) != channels:
            raise CvBridgeError(
                f"encoding {encoding} does not match an image with {channels} channels"
            )
        message = Image()
        if header is not None:
            message.header = header
        message.height = int(image.shape[0])
        message.width = int(image.shape[1])
        message.encoding = encoding
        message.step = int(image.shape[1] * channels)
        message.data.frombytes(image.tobytes())
        return message

    def imgmsg_to_cv2(self, img_msg, desired_encoding="passthrough"):
        if img_msg.encoding not in CHANNELS:
            raise CvBridgeError(f"encoding {img_msg.encoding} is not faked")
        channels = CHANNELS[img_msg.encoding]
        shape = (
            (img_msg.height, img_msg.width)
            if channels == 1
            else (img_msg.height, img_msg.width, channels)
        )
        image = np.frombuffer(img_msg.data, dtype=np.uint8).reshape(shape).copy()
        if desired_encoding in ("passthrough", img_msg.encoding):
            return image
        conversions = {
            ("rgb8", "bgr8"): cv2.COLOR_RGB2BGR,
            ("bgr8", "rgb8"): cv2.COLOR_BGR2RGB,
            ("rgb8", "mono8"): cv2.COLOR_RGB2GRAY,
            ("bgr8", "mono8"): cv2.COLOR_BGR2GRAY,
            ("mono8", "rgb8"): cv2.COLOR_GRAY2RGB,
            ("mono8", "bgr8"): cv2.COLOR_GRAY2BGR,
        }
        if (img_msg.encoding, desired_encoding) not in conversions:
            raise CvBridgeError(f"cannot convert {img_msg.encoding} to {desired_encoding}")
        return cv2.cvtColor(image, conversions[(img_msg.encoding, desired_encoding)])
