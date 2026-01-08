import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import sys
import threading

class PromptPublisher(Node):
    def __init__(self):
        super().__init__('prompt_publisher')
        self.publisher_ = self.create_publisher(String, '/ai/instruction', 10)
        self.get_logger().info('Prompt Publisher Node Started.')
        self.get_logger().info('Please type your instruction and press ENTER.')

    def publish_prompt(self, text):
        msg = String()
        msg.data = text
        self.publisher_.publish(msg)
        self.get_logger().info(f'Published: "{text}"')

def input_thread(node):
    while rclpy.ok():
        try:
            # Use standard input to get prompt
            text = input("Enter instruction: ")
            if text.strip():
                node.publish_prompt(text)
        except EOFError:
            break
        except Exception as e:
            print(f"Error reading input: {e}")

def main(args=None):
    rclpy.init(args=args)
    node = PromptPublisher()
    
    # Run input in a separate thread so it doesn't block ROS spinning (if we added callbacks later)
    # Although for this simple publisher, spinning isn't strictly necessary for publishing,
    # it's good practice in case we add subscribers later.
    t = threading.Thread(target=input_thread, args=(node,), daemon=True)
    t.start()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
