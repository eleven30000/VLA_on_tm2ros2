import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import numpy as np
import time
import os

# JAX Memory Optimization
# Force JAX to use CPU because the model (11GB) cannot fit in GTX 1650 Ti (4GB VRAM).
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

# OpenPI Imports
from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download

class Pi0InferenceNode(Node):
    def __init__(self):
        super().__init__('pi0_inference_node')
        
        # --- Parameters & State ---
        self.bridge = CvBridge()
        self.latest_image = None
        self.latest_prompt = None
        self.latest_joints = None
        self.robot_status = "IDLE" # Default to IDLE to allow first move if not published yet, or better "UNKNOWN"
        
        # --- Subscribers ---
        # 1. Image from Webcam
        self.create_subscription(
            Image, 
            '/techman_image', 
            self.image_callback, 
            10
        )
        
        # 2. Prompt from User
        self.create_subscription(
            String,
            '/ai/instruction',
            self.prompt_callback,
            10
        )

        # 3. Current Robot Joints
        self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_callback,
            10
        )

        # 4. Robot Status (from simple_move_demo)
        self.create_subscription(
            String,
            '/robot_status',
            self.status_callback,
            10
        )

        # --- Publishers ---
        # Output: Target Joints
        self.target_pub = self.create_publisher(JointState, '/ai/target_joints', 10)

        # --- Model Loading (Placeholder) ---
        self.get_logger().info('Loading PI0.5 Model... (Placeholder)')
        self.model = self.load_model()
        self.get_logger().info('Model Loaded. Waiting for inputs...')
        
        # --- Inference Timer ---
        # Check for inference opportunities periodically (e.g., 10Hz)
        self.create_timer(0.1, self.inference_loop)

    def load_model(self):
        """
        Loads the PI0.5 model using openpi libraries.
        """
        self.get_logger().info("Configuring PI0 Fast model (pi0_fast_droid)...")
        try:
            # 1. Load Config
            config = _config.get_config("pi0_fast_droid")
            
            # 2. Download Checkpoint (if needed)
            self.get_logger().info("Downloading/Checking checkpoint (this may take a while)...")
            checkpoint_dir = download.maybe_download("gs://openpi-assets/checkpoints/pi0_fast_droid")
            
            # 3. Create Policy
            self.get_logger().info(f"Loading policy from {checkpoint_dir}...")
            policy = policy_config.create_trained_policy(config, checkpoint_dir)
            
            self.get_logger().info("PI0.5 Model Loaded Successfully!")
            return policy
            
        except Exception as e:
            self.get_logger().error(f"Failed to load model: {e}")
            return None

    def image_callback(self, msg):
        try:
            # Convert ROS Image to OpenCV image
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.latest_image = cv_image
        except Exception as e:
            self.get_logger().error(f'Image conversion failed: {e}')

    def prompt_callback(self, msg):
        self.latest_prompt = msg.data
        self.get_logger().info(f'Received Prompt: "{self.latest_prompt}"')

    def joint_state_callback(self, msg):
        # Store current joints (might be needed for the model state)
        # Note: mapping might be needed if order differs, but for now we assume standard order
        self.latest_joints = msg

    def status_callback(self, msg):
        self.robot_status = msg.data

    def inference_loop(self):
        # Condition 1: Robot must be IDLE (not moving)
        if self.robot_status != "IDLE":
            return

        # Condition 2: Must have inputs (Image & Prompt)
        if self.latest_image is None:
            # self.get_logger().info('Waiting for image...', throttle_duration_sec=5)
            return
            
        if self.latest_prompt is None:
            # self.get_logger().info('Waiting for prompt...', throttle_duration_sec=5)
            return

        # Logic: We only run inference ONCE per prompt? 
        # Or continuous? For VLA, usually it's continuous until task done.
        # But for this demo, let's assume:
        # If we have a prompt and we are IDLE, we generate a move.
        # To prevent infinite loop of same move, we might need a flag or consume the prompt.
        # For now, let's CONSUME the prompt after generating a move.
        
        self.get_logger().info(f'Running Inference... Prompt: "{self.latest_prompt}"')
        
        # --- Run Model (Placeholder) ---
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
            
            # Consume prompt to stop repeating
            # User must send prompt again for next move
            self.latest_prompt = None 
            
    def run_model_inference(self, model, image, prompt, current_joints):
        """
        Executes the policy inference.
        """
        if model is None:
            self.get_logger().error("Model is not loaded!")
            return None

        try:
            # 1. Preprocess Image (BGR -> RGB) & RESIZE
            # OpenPI expects 224x224 RGB images. 
            # Resizing BEFORE passing to JAX/Model is critical to save memory on CPU.
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_rgb = cv2.resize(image_rgb, (224, 224))
            
            # 2. Construct Observation
            # Droid Policy requires:
            # - observation/exterior_image_1_left
            # - observation/wrist_image_left
            # - observation/joint_position (7-dim: 6 joints + 1 gripper)
            # - observation/gripper_position (1-dim)
            # - prompt

            # Placeholder for wrist image (using blank black image to save memory)
            # Duplicating the main image doubles memory usage. Using black 224x224 is safer.
            wrist_image = np.zeros((224, 224, 3), dtype=np.uint8) 
            
            # Construct 7-dim joint position (6 robot joints + 1 gripper)
            # TM Robot joints are 6-dim. Gripper is assumed 0 (Open) or 1 (Closed).
            # We use a dummy value for gripper since we don't have feedback yet.
            gripper_pos = np.array([0.0], dtype=np.float32) 
            
            if current_joints is not None:
                # Ensure we strictly have 6 joints. 
                # If msg has more/less, we need to handle it. Assuming correct 6-dim here.
                joints_6d = np.array(current_joints.position[:6], dtype=np.float32)
                joint_position_7d = np.concatenate([joints_6d, gripper_pos])
            else:
                 self.get_logger().warn("No joint states received yet. Using zeros.")
                 joint_position_7d = np.zeros(7, dtype=np.float32)

            observation = {
                "observation/exterior_image_1_left": image_rgb,
                "observation/wrist_image_left": wrist_image,
                "observation/joint_position": joint_position_7d,
                "observation/gripper_position": gripper_pos,
                "prompt": prompt
            }
            
            # 3. Run Inference
            self.get_logger().info("Running policy.infer()...")
            result = model.infer(observation)
            
            # 4. Extract Actions
            # The result is usually a dictionary containing "actions"
            # Actions might be a chunk of joint positions (seq_len, num_joints)
            actions = result["actions"]
            
            # Take the first action in the chunk (immediate next step)
            # Droid env usually has 7 dim (include gripper) or 6 dim
            # We need to check the shape.
            
            first_action = actions[0] # Assuming shape is [chunk_size, action_dim]
            
            self.get_logger().info(f"Raw Action output: {first_action}")
            
            # TM Robot has 6 joints. If output has 7 (gripper), we slice it.
            # If output has < 6, we pad (unlikely for Droid).
            # Droid typically: 6 joints + 1 gripper.
            
            target_joints = [float(x) for x in first_action[:6]]
            
            # Conversion/Safety checks can be added here
            
            return target_joints

        except Exception as e:
            self.get_logger().error(f"Inference failed: {e}")
            return None

def main(args=None):
    rclpy.init(args=args)
    node = Pi0InferenceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
