import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import time

class MockPI0(Node):
    def __init__(self):
        super().__init__('mock_pi0')
        self.publisher_ = self.create_publisher(JointState, '/ai/target_joints', 10)
        self.timer = self.create_timer(5.0, self.timer_callback) # publish every 5 seconds
        self.step = 0
        self.get_logger().info('Mock PI0 Started. Publishing commands every 5 seconds...')

    def timer_callback(self):
        msg = JointState()
        msg.name = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']
        
        if self.step == 0:
             # Home
             msg.position = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
             self.get_logger().info('Publishing: HOME')
        elif self.step == 1:
             # Pose A
             msg.position = [0.5, -0.5, 1.0, 0.0, 1.57, 0.0]
             self.get_logger().info('Publishing: POSE A')
        elif self.step == 2:
             # Pose B
             msg.position = [-1.0, 0.0, 1.0, 0.0, 1.57, 1.0]
             self.get_logger().info('Publishing: POSE B')
        
        self.publisher_.publish(msg)
        self.step = (self.step + 1) % 3

def main(args=None):
    rclpy.init(args=args)
    node = MockPI0()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
