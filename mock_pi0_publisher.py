import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import numpy as np
import time

# Mock Node that mimics Pi0InferenceNode structure but without OpenPI/GPU dependency
class MockPi0InferenceNode(Node):
    def __init__(self):
        super().__init__('mock_pi0_inference_node')
        
        # --- Parameters & State ---
        self.bridge = CvBridge()
        self.latest_image = None
        self.latest_prompt = None
        self.latest_joints = None
        self.robot_status = "IDLE" 
        
        # --- Subscribers (Same as real node) ---
        self.create_subscription(Image, '/techman_image', self.image_callback, 10)
        self.create_subscription(String, '/ai/instruction', self.prompt_callback, 10)
        self.create_subscription(JointState, '/joint_states', self.joint_state_callback, 10)
        self.create_subscription(String, '/robot_status', self.status_callback, 10)

        # --- Publishers ---
        self.target_pub = self.create_publisher(JointState, '/ai/target_joints', 10)

        # --- Model Loading (Mock) ---
        self.get_logger().info('Loading MOCK PI0 Model...')
        self.model = self.load_model()
        self.get_logger().info('MOCK Model Loaded. Waiting for inputs...')
        
        # --- Inference Timer ---
        self.create_timer(0.1, self.inference_loop)

    def load_model(self):
        """
        Mock load_model. Returns a dummy object.
        """
        time.sleep(1) # Simulate loading time
        return "MOCK_MODEL_OBJECT"

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.latest_image = cv_image
        except Exception as e:
            self.get_logger().error(f'Image conversion failed: {e}')

    def prompt_callback(self, msg):
        self.latest_prompt = msg.data
        self.get_logger().info(f'Received Prompt: "{self.latest_prompt}"')

    def joint_state_callback(self, msg):
        self.latest_joints = msg

    def status_callback(self, msg):
        self.robot_status = msg.data

    def inference_loop(self):
        # 1. Robot must be IDLE
        if self.robot_status != "IDLE":
            return

        # 2. Must have inputs
        if self.latest_image is None:
            return
            
        if self.latest_prompt is None:
            return
        
        self.get_logger().info(f'Running MOCK Inference... Prompt: "{self.latest_prompt}"')
        
        # --- Run Mock Inference ---
        target_joints = self.run_model_inference(
            self.model, 
            self.latest_image, 
            self.latest_prompt, 
            self.latest_joints
        )
        
        if target_joints:
            # Publish Result
            msg = JointState()
            msg.name = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']
            msg.position = target_joints
            self.target_pub.publish(msg)
            self.get_logger().info(f'Target Published: {target_joints}')
            
            # Consume prompt
            self.latest_prompt = None 

    def run_model_inference(self, model, image, prompt, current_joints):
        """
        Mock inference logic. Returns dummy targets based on prompt or random.
        """
        if model is None:
            return None

        # Simulate inference computation
        time.sleep(0.5)
        
        self.get_logger().info(f"Mocking inference for prompt: {prompt}")

        # Simple logic to generate different moves based on prompt
        # Default Pose (Home-ish)
        target = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        
        if "left" in prompt.lower():
            target = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
        elif "right" in prompt.lower():
            target = [-0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
        elif current_joints is not None:
            # If no keyword, just add small movement to current
            current_pos = np.array(current_joints.position[:6])
            # Add small random noise to simulate 'adjustment'
            target = (current_pos + np.random.uniform(-0.1, 0.1, 6)).tolist()
            
        return target

def main(args=None):
    rclpy.init(args=args)
    node = MockPi0InferenceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()