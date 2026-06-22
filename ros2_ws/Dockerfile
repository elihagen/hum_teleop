# ROS 2 Jazzy + MoveIt 2 + Gazebo (gz) + this teleop workspace, with a
# browser-based desktop (noVNC) so it runs on macOS with no XQuartz / no Linux.
#
#   docker build -t g1teleop ros2_ws            # or: docker compose -f ros2_ws/docker-compose.yml build
#
# Then open http://localhost:6080/vnc.html for the GUI (RViz/Gazebo show there).
# See ros2_ws/src/g1_upper_body_teleop/README.md ("Running on macOS").
#
# Built for linux/amd64 by default (see docker-compose.yml) so the mediapipe
# wheel installs cleanly; on Apple Silicon that runs under emulation.

FROM osrf/ros:jazzy-desktop-full

SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive
# software GL (llvmpipe) — there is no GPU inside the container
ENV LIBGL_ALWAYS_SOFTWARE=1
ENV DISPLAY=:1

# --- ROS / MoveIt / sim / control + the browser-desktop stack ---
# `apt upgrade` first: the base image pins older ROS packages, and installing the
# newer ros2_control/gazebo packages below would otherwise mismatch ABIs (e.g.
# controller_manager vs diagnostic_updater -> "undefined symbol" at runtime).
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends \
      ros-jazzy-moveit \
      ros-jazzy-moveit-servo \
      ros-jazzy-moveit-configs-utils \
      ros-jazzy-ros-gz \
      ros-jazzy-gz-ros2-control \
      ros-jazzy-ros2-control \
      ros-jazzy-ros2-controllers \
      ros-jazzy-joint-state-publisher \
      ros-jazzy-xacro \
      python3-pip python3-opencv \
      tigervnc-standalone-server tigervnc-common \
      novnc python3-websockify \
      openbox xterm supervisor \
      dbus-x11 x11-xserver-utils mesa-utils libgl1-mesa-dri \
    && rm -rf /var/lib/apt/lists/*

# Tracking deps. mediapipe pulls its own numpy + opencv-contrib-python.
#  --break-system-packages: Ubuntu 24.04 python is externally managed (PEP 668).
#  --ignore-installed: don't try to uninstall the Debian-managed numpy (it has
#    no RECORD file, so pip can't remove it) — install fresh into /usr/local,
#    which takes precedence. opencv-python is left out on purpose: it would
#    fight mediapipe's opencv-contrib-python over cv2, and python3-opencv (apt)
#    already provides cv2 as a fallback.
RUN pip3 install --no-cache-dir --break-system-packages --ignore-installed \
      "mediapipe>=0.10.9"

# MediaPipe Tasks model files (the Tasks API replaced the old mp.solutions API).
# Downloaded with Python urllib (already present) to keep the apt layer cached.
RUN mkdir -p /opt/mediapipe_models && python3 - <<'PY'
import urllib.request
base = "https://storage.googleapis.com/mediapipe-models"
files = {
    "/opt/mediapipe_models/hand_landmarker.task":
        f"{base}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "/opt/mediapipe_models/pose_landmarker.task":
        f"{base}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
}
for dst, url in files.items():
    print("downloading", url)
    urllib.request.urlretrieve(url, dst)
    print("  ->", dst)
PY

# noVNC ships vnc.html but not index.html in some versions; symlink so the bare URL works
RUN ln -sf /usr/share/novnc/vnc.html /usr/share/novnc/index.html || true

WORKDIR /ws
COPY . /ws

RUN source /opt/ros/jazzy/setup.bash && \
    colcon build --packages-select g1_upper_body_teleop g1_moveit_config

# auto-source ROS + workspace in every interactive shell (docker exec)
RUN echo "source /opt/ros/jazzy/setup.bash" >> /root/.bashrc && \
    echo "source /ws/install/setup.bash"   >> /root/.bashrc && \
    echo "export DISPLAY=:1"                >> /root/.bashrc

COPY docker/supervisord.conf /etc/supervisor/conf.d/teleop.conf

EXPOSE 6080 5901
# starts Xvnc + openbox + noVNC and keeps them alive
CMD ["/usr/bin/supervisord", "-c", "/etc/supervisor/conf.d/teleop.conf"]
