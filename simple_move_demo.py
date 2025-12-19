import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint
from sensor_msgs.msg import JointState
import time

class SimpleMoveDemo(Node):
    def __init__(self):
        super().__init__('simple_move_demo')
        # 1. 建立 Action Client 連線到 MoveIt
        self._action_client = ActionClient(self, MoveGroup, 'move_action')

    def send_goal(self):
        # 2. 定義目標角度 (單位: 弧度)
        # 這裡設定一個簡單的姿勢: 每個關節都轉一點點
        # joint_1 ~ joint_6
        target_joints = [0.5, -0.5, 0.5, 0.0, 1.57, 0.0]
        joint_names = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']

        goal_msg = MoveGroup.Goal()

        # 設定: 這是 "規劃 + 執行" 的請求
        goal_msg.planning_options.plan_only = False
        goal_msg.request.group_name = 'tmr_arm'
        
        # 設定: 從 "目前狀態" 開始規劃
        # 這是關鍵！如果不設這個，MoveIt 會以為你要從全零位置開始
        goal_msg.request.start_state.is_diff = True

        # 設定: 目標限制 (Constraints)
        # 把所有關節目標打包進去
        target_constraints = Constraints()
        # 注意：關節空間目標不需要 frame_id，只需指定關節名稱
        target_constraints.name = "goal"
        
        for i, val in enumerate(target_joints):
            jc = JointConstraint()
            jc.joint_name = joint_names[i]
            jc.position = float(val)
            jc.tolerance_above = 0.01
            jc.tolerance_below = 0.01
            jc.weight = 1.0
            target_constraints.joint_constraints.append(jc)

        goal_msg.request.goal_constraints.append(target_constraints)

        # 3. 等待伺服器連線
        self.get_logger().info('正在等待 MoveIt Action Server...')
        if not self._action_client.wait_for_server(timeout_sec=5.0):
             self.get_logger().error('找不到 MoveIt Server! 請確認 demo.launch.py 有在執行。')
             return

        # 4. 發送指令
        self.get_logger().info('伺服器已連線，發送移動指令...')
        self._send_goal_future = self._action_client.send_goal_async(goal_msg)
        self._send_goal_future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().info('指令被拒絕 (Goal Rejected)')
            return

        self.get_logger().info('指令已接收 (Goal Accepted)，正在規劃並移動...')
        self._get_result_future = goal_handle.get_result_async()
        self._get_result_future.add_done_callback(self.get_result_callback)

    def get_result_callback(self, future):
        result = future.result().result
        error_code = result.error_code.val
        
        if error_code == 1:
             self.get_logger().info('\n>>> 成功！ (Motion Succeeded) <<<\n')
        else:
             self.get_logger().info(f'\n>>> 失敗 (Failed) - Error Code: {error_code} <<<\n')
        
        rclpy.shutdown()

def main(args=None):
    rclpy.init(args=args)
    node = SimpleMoveDemo()
    node.send_goal()
    rclpy.spin(node)

if __name__ == '__main__':
    main()
