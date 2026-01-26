import threading
import numpy as np
import socket
import struct
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

class WebcamPub(Node):
    def __init__(self):
        super().__init__('webcam_pub')
        self.declare_parameter('mode', 'tcp_receiver') # 'local' or 'tcp_receiver'
        self.declare_parameter('video_device', 0)
        self.declare_parameter('server_ip', '0.0.0.0') # For sending mode (not used in receiver mode)
        self.declare_parameter('server_port', 6666)
        
        self.mode = self.get_parameter('mode').get_parameter_value().string_value
        self.port = self.get_parameter('server_port').get_parameter_value().integer_value
        
        self.publisher_ = self.create_publisher(Image, 'techman_image', 10)
        self.bridge = CvBridge()
        
        if self.mode == 'tcp_receiver':
            self.get_logger().info(f"Starting in TCP Receiver Mode. Listening on port {self.port}")
            self.cap = None
            self.client_socket = None
            self.running = True
            self.server_thread = threading.Thread(target=self.tcp_server_loop)
            self.server_thread.start()
        else:
            # Local Mode (Sender)
            device_id = self.get_parameter('video_device').get_parameter_value().integer_value
            self.server_ip = self.get_parameter('server_ip').get_parameter_value().string_value
            
            self.timer = self.create_timer(0.033, self.timer_callback) # ~30fps
            self.cap = cv2.VideoCapture(device_id)
            
            # TCP Client Setup
            self.client_socket = None
            self.connect_to_server()
            
            if not self.cap.isOpened():
                self.get_logger().error(f"Could not open webcam (device {device_id})")
            else:
                self.get_logger().info(f"Webcam opened successfully (device {device_id})")

    def tcp_server_loop(self):
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_socket.bind(('0.0.0.0', self.port))
        server_socket.listen(1)
        
        while self.running and rclpy.ok():
            self.get_logger().info("Waiting for incoming connection...")
            try:
                server_socket.settimeout(1.0)
                conn, addr = server_socket.accept()
                self.get_logger().info(f"Connected to streamer at {addr}")
                
                data = b""
                payload_size = struct.calcsize(">L")
                
                while self.running and rclpy.ok():
                    while len(data) < payload_size:
                        packet = conn.recv(4096)
                        if not packet: break
                        data += packet
                    
                    if len(data) < payload_size: break
                    
                    packed_msg_size = data[:payload_size]
                    data = data[payload_size:]
                    msg_size = struct.unpack(">L", packed_msg_size)[0]
                    
                    while len(data) < msg_size:
                        data += conn.recv(4096)
                    
                    frame_data = data[:msg_size]
                    data = data[msg_size:]
                    
                    frame = cv2.imdecode(np.frombuffer(frame_data, dtype='uint8'), cv2.IMREAD_COLOR)
                    
                    if frame is not None:
                        msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
                        self.publisher_.publish(msg)
                        
            except socket.timeout:
                continue
            except Exception as e:
                self.get_logger().error(f"Connection error: {e}")
                
        server_socket.close()

    def connect_to_server(self):
        try:
            if self.server_ip != '0.0.0.0':
                self.client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.client_socket.connect((self.server_ip, self.port))
                self.get_logger().info(f"Connected to video server at {self.server_ip}:{self.port}")
            else:
                self.get_logger().info("Server IP not set (default 0.0.0.0). Streaming disabled.")
        except Exception as e:
            self.get_logger().warn(f"Failed to connect to video server: {e}. Will retry...")
            self.client_socket = None

    def timer_callback(self):
        if self.mode != 'local': return
        
        ret, frame = self.cap.read()
        if ret:
            # Publish to ROS 2
            msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
            self.publisher_.publish(msg)

            # Send to TCP Server
            if self.client_socket is None and self.server_ip != '0.0.0.0':
                 # Simple retry logic (could be improved with a separate timer)
                 pass 
            
            if self.client_socket:
                try:
                    # Compress frame
                    result, frame_jpg = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
                    if result:
                        data = frame_jpg.tobytes()
                        size = len(data)
                        # Send 4-byte size + data
                        self.client_socket.sendall(struct.pack(">L", size) + data)
                except Exception as e:
                    self.get_logger().error(f"Error sending frame: {e}")
                    self.client_socket.close()
                    self.client_socket = None

    def __del__(self):
        self.running = False
        if hasattr(self, 'cap') and self.cap and self.cap.isOpened():
            self.cap.release()
        if self.client_socket:
            self.client_socket.close()

def main(args=None):
    rclpy.init(args=args)
    node = WebcamPub()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()

