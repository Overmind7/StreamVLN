import io
import json
import math
import threading
import time

import PIL.Image as PIL_Image
import numpy as np
import requests
import rospy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from tf.transformations import euler_from_quaternion

from pid_controller import PID_controller
from utils import ReadWriteLock


policy_init = True
pid = PID_controller(Kp_trans=3.0, Kd_trans=0.5, Kp_yaw=3.0, Kd_yaw=0.5, max_v=1.0, max_w=1.2)
manager = None


rgb_rw_lock = ReadWriteLock()
depth_rw_lock = ReadWriteLock()
odom_rw_lock = ReadWriteLock()


def eval_vln(image, depth, camera_pose, instruction, url="http://localhost:5801/eval_vln"):
    global policy_init
    image = PIL_Image.fromarray(image)
    image_bytes = io.BytesIO()
    image.save(image_bytes, format="jpeg")
    image_bytes.seek(0)

    data = {"reset": policy_init}
    json_data = json.dumps(data)
    policy_init = False

    files = {"image": ("rgb_image", image_bytes, "image/jpg")}
    start = time.time()
    response = requests.post(url, files=files, data={"json": json_data}, timeout=150)
    rospy.loginfo(f"total time(delay + policy): {time.time() - start}")
    rospy.loginfo(response.text)

    action = json.loads(response.text)["action"]
    return action


def control_thread():
    while not rospy.is_shutdown():
        homo_odom = manager.homo_odom.copy() if manager.homo_odom is not None else None
        vel = manager.vel.copy() if manager.vel is not None else None
        homo_goal = manager.homo_goal.copy() if manager.homo_goal is not None else None
        e_p, e_r = 0.0, 0.0
        if homo_odom is not None and vel is not None and homo_goal is not None:
            v, w, e_p, e_r = pid.solve(homo_odom, homo_goal, vel)
            manager.move(v, 0, w)
        if abs(e_p) < 0.1 and abs(e_r) < 0.1:
            manager.trigger_replan()
        time.sleep(0.1)


def planning_thread():
    while not rospy.is_shutdown():
        if not manager.should_plan:
            time.sleep(0.05)
            continue

        rgb_rw_lock.acquire_read()
        rgb_image = manager.rgb_image
        rgb_rw_lock.release_read()

        if rgb_image is None:
            time.sleep(0.1)
            continue

        actions = eval_vln(rgb_image, None, None, None)
        odom_rw_lock.acquire_write()
        manager.should_plan = False
        manager.request_cnt += 1
        manager.incremental_change_goal(actions)
        odom_rw_lock.release_write()
        time.sleep(0.1)


class Ros1VlnClient:
    def __init__(self):
        self.rgb_topic = rospy.get_param("~rgb_topic", "/camera/camera/color/image_raw")
        self.odom_topic = rospy.get_param("~odom_topic", "/odom")
        self.cmd_vel_topic = rospy.get_param("~cmd_vel_topic", "/cmd_vel")
        self.odom_downsample = rospy.get_param("~odom_downsample", 5)

        self.rgb_sub = rospy.Subscriber(self.rgb_topic, Image, self.rgb_callback, queue_size=1)
        self.odom_sub = rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback, queue_size=10)
        self.control_pub = rospy.Publisher(self.cmd_vel_topic, Twist, queue_size=5)

        self.cv_bridge = CvBridge()
        self.rgb_image = None
        self.depth_image = None
        self.homo_goal = None
        self.homo_odom = None
        self.vel = None

        self.request_cnt = 0
        self.odom_cnt = 0

        self.should_plan = False
        self.last_plan_time = 0.0

    def rgb_callback(self, msg):
        rgb_rw_lock.acquire_write()
        raw_image = self.cv_bridge.imgmsg_to_cv2(msg, "bgr8")[:, :, :]
        self.rgb_image = raw_image
        rgb_rw_lock.release_write()

    def odom_callback(self, msg):
        self.odom_cnt += 1
        if self.odom_cnt % self.odom_downsample != 0:
            return

        orientation_q = msg.pose.pose.orientation
        roll, pitch, yaw = euler_from_quaternion([
            orientation_q.x,
            orientation_q.y,
            orientation_q.z,
            orientation_q.w,
        ])

        odom_rw_lock.acquire_write()
        R0 = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        self.homo_odom = np.eye(4)
        self.homo_odom[:2, :2] = R0
        self.homo_odom[:2, 3] = [msg.pose.pose.position.x, msg.pose.pose.position.y]
        self.vel = [msg.twist.twist.linear.x, msg.twist.twist.angular.z]

        if self.odom_cnt == self.odom_downsample:
            self.homo_goal = self.homo_odom.copy()
        odom_rw_lock.release_write()

    def trigger_replan(self):
        self.should_plan = True

    def incremental_change_goal(self, actions):
        if self.homo_goal is None:
            raise ValueError("Please initialize homo_goal before change it!")
        homo_goal = self.homo_goal

        for each_action in actions:
            if each_action == 0:
                pass
            elif each_action == 1:
                yaw = math.atan2(homo_goal[1, 0], homo_goal[0, 0])
                homo_goal[0, 3] += 0.25 * np.cos(yaw)
                homo_goal[1, 3] += 0.25 * np.sin(yaw)
            elif each_action == 2:
                angle = math.radians(15)
                rotation_matrix = np.array(
                    [
                        [math.cos(angle), -math.sin(angle), 0],
                        [math.sin(angle), math.cos(angle), 0],
                        [0, 0, 1],
                    ]
                )
                homo_goal[:3, :3] = np.dot(rotation_matrix, homo_goal[:3, :3])
            elif each_action == 3:
                angle = -math.radians(15.0)
                rotation_matrix = np.array(
                    [
                        [math.cos(angle), -math.sin(angle), 0],
                        [math.sin(angle), math.cos(angle), 0],
                        [0, 0, 1],
                    ]
                )
                homo_goal[:3, :3] = np.dot(rotation_matrix, homo_goal[:3, :3])
        self.homo_goal = homo_goal

    def move(self, vx, vy, vyaw):
        twist = Twist()
        twist.linear.x = vx
        twist.linear.y = vy
        twist.angular.z = vyaw
        self.control_pub.publish(twist)


def main():
    global manager
    rospy.init_node("ros1_vln_client")

    manager = Ros1VlnClient()

    control_thread_instance = threading.Thread(target=control_thread)
    planning_thread_instance = threading.Thread(target=planning_thread)

    control_thread_instance.start()
    planning_thread_instance.start()

    try:
        rospy.spin()
    except KeyboardInterrupt:
        rospy.loginfo("Shutting down ros1_vln_client")


if __name__ == "__main__":
    main()
