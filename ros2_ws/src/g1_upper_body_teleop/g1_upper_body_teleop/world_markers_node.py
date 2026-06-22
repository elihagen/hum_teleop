#!/usr/bin/env python3
"""
world_markers_node — draw the Gazebo table + pickable items in RViz.

Gazebo runs headless, so RViz is the view. Each item in pickplace.sdf carries a
PosePublisher; ros_gz_bridge republishes those as PoseStamped on
/model/<name>/pose. This node subscribes to them and publishes a MarkerArray:

  * a static marker for the table (fixed pose, from the SDF)
  * a live marker per item that follows its bridged pose (so you see it move
    when the robot nudges/pushes/lifts it)

The item list mirrors worlds/pickplace.sdf — keep them in sync.
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA

# name -> (shape, dimensions, rgb). Matches pickplace.sdf.
ITEMS = {
    "item_box_a": ("box", (0.05, 0.05, 0.05), (0.9, 0.25, 0.25)),
    "item_box_b": ("box", (0.05, 0.05, 0.05), (0.25, 0.55, 1.0)),
    "item_can":   ("cylinder", (0.06, 0.06, 0.10), (0.25, 0.85, 0.35)),
}
# static table: (center xyz, size xyz, rgb) — matches the SDF pedestal
TABLE = ((0.34, 0.0, 0.575), (0.36, 0.8, 1.15), (0.6, 0.45, 0.3))


class WorldMarkersNode(Node):
    def __init__(self):
        super().__init__("world_markers_node")
        self.declare_parameter("frame", "world")
        self.frame = self.get_parameter("frame").value

        self.poses = {}
        for name in ITEMS:
            self.create_subscription(
                PoseStamped, f"/model/{name}/pose",
                lambda m, n=name: self.poses.__setitem__(n, m.pose), 10)

        self.pub = self.create_publisher(MarkerArray, "/world/markers", 5)
        self.timer = self.create_timer(0.1, self._tick)   # 10 Hz
        self.get_logger().info("world_markers up: drawing table + items in RViz")

    def _tick(self):
        ma = MarkerArray()
        ma.markers.append(self._table_marker())
        for i, (name, (shape, dims, rgb)) in enumerate(ITEMS.items()):
            pose = self.poses.get(name)
            if pose is None:
                continue
            ma.markers.append(self._item_marker(i + 1, shape, dims, rgb, pose))
        self.pub.publish(ma)

    def _table_marker(self):
        (cx, cy, cz), (sx, sy, sz), rgb = TABLE
        m = self._base(0, "box", (sx, sy, sz), rgb)
        m.pose.position.x, m.pose.position.y, m.pose.position.z = cx, cy, cz
        m.pose.orientation.w = 1.0
        return m

    def _item_marker(self, mid, shape, dims, rgb, pose):
        m = self._base(mid, shape, dims, rgb)
        m.pose = pose
        return m

    def _base(self, mid, shape, dims, rgb):
        m = Marker()
        m.header.frame_id = self.frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = "world"
        m.id = mid
        m.type = Marker.CYLINDER if shape == "cylinder" else Marker.CUBE
        m.action = Marker.ADD
        m.scale.x, m.scale.y, m.scale.z = float(dims[0]), float(dims[1]), float(dims[2])
        m.color = ColorRGBA(r=float(rgb[0]), g=float(rgb[1]), b=float(rgb[2]), a=1.0)
        m.pose.orientation.w = 1.0
        return m


def main(args=None):
    rclpy.init(args=args)
    node = WorldMarkersNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
