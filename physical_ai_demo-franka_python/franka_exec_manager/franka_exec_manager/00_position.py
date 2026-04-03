#!/usr/bin/env python3
import rclpy
from rclpy.node import Node

import tf2_ros
from tf2_ros import TransformException


class EePosePrinter(Node):
    def __init__(self):
        super().__init__("ee_pose_printer")

        # Parameters
        self.declare_parameter("parent_frame", "link0")
        self.declare_parameter("child_frame", "end_effector_link")
        self.declare_parameter("rate_hz", 5.0)

        self.parent_frame = self.get_parameter("parent_frame").get_parameter_value().string_value
        self.child_frame = self.get_parameter("child_frame").get_parameter_value().string_value
        self.rate_hz = self.get_parameter("rate_hz").get_parameter_value().double_value

        # TF buffer/listener
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        period = 1.0 / max(self.rate_hz, 0.1)
        self.timer = self.create_timer(period, self.on_timer)

        self.get_logger().info(
            f"Printing TF: parent='{self.parent_frame}' -> child='{self.child_frame}' @ {self.rate_hz:.2f} Hz"
        )

    def on_timer(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                self.parent_frame,
                self.child_frame,
                rclpy.time.Time(),  # latest
            )
            t = tf.transform.translation
            q = tf.transform.rotation

            self.get_logger().info(
                f"{self.parent_frame} -> {self.child_frame} | "
                f"pos [m] = ({t.x:+.4f}, {t.y:+.4f}, {t.z:+.4f}) | "
                f"quat = ({q.x:+.4f}, {q.y:+.4f}, {q.z:+.4f}, {q.w:+.4f})"
            )

        except TransformException as e:
            self.get_logger().warn(f"TF lookup failed: {e}")


def main():
    rclpy.init()
    node = EePosePrinter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
