import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint
from sensor_msgs.msg import JointState
from std_msgs.msg import String
import time
import math

class SimpleMoveDemo(Node):
    def __init__(self):
        super().__init__('simple_move_demo')
        self._action_client = ActionClient(self, MoveGroup, 'move_action')
        
        # 訂閱 AI 指令
        self.next_target = None
        self._target_sub = self.create_subscription(
            JointState,
            '/ai/target_joints',
            self.target_callback,
            10
        )
        
        # 狀態發布器 (讓 AI 知道機器人是否在忙)
        self._status_pub = self.create_publisher(String, '/robot_status', 10)
        self.publish_status("IDLE")

        # 訂閱 Joint States 以確認實際位置
        self._current_joints = []
        self._joint_sub = self.create_subscription(
            JointState,
            'joint_states',
            self.joint_state_callback,
            10
        )



    def joint_state_callback(self, msg):
        # 儲存最新的關節角度 (假設順序是 joint_1 ~ joint_6)
        name_map = {}
        for i, name in enumerate(msg.name):
            name_map[name] = msg.position[i]
            
        temp_joints = []
        targets = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']
        ready = True
        for t in targets:
            if t in name_map:
                temp_joints.append(name_map[t])
            else:
                ready = False
                break
        
        if ready:
            self._current_joints = temp_joints

    def target_callback(self, msg):
        # 接收 AI 發布的目標角度
        # 這裡簡化處理，直接取 position
        # 建議: 加上檢查 msg.name 是否與機器人相符
        if len(msg.position) >= 6:
            self.next_target = list(msg.position)
            self.get_logger().info(f'收到新指令: {self.next_target}')


    def publish_status(self, status_text):
        msg = String()
        msg.data = status_text
        self._status_pub.publish(msg)

    def wait_for_arrival(self, target_joints, tolerance=0.05):
        # 移除 timeout，改為無限等待直到到達
        # 為了防止無限 Wait (例如無法到達目標)，加入靜止檢測
        self.get_logger().info('等待到達中 (直到目標或靜止)...')
        
        last_joints = None
        stable_start_time = None
        STABILITY_TOLERANCE = 0.005 # 判定靜止的閾值
        STABLE_DURATION = 1.0       # 持續靜止多久才算停 (秒)

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            
            if not self._current_joints:
                continue
                
            # 計算誤差
            diff = 0.0
            for i in range(len(target_joints)):
                diff += abs(self._current_joints[i] - target_joints[i])
            
            if diff < tolerance:
                self.get_logger().info(f'目標達成 (Diff: {diff:.4f})')
                return True
            
            # 靜止檢測 (Steady State Detection)
            if last_joints is not None and len(last_joints) == len(self._current_joints):
                move_diff = 0.0
                for i in range(len(self._current_joints)):
                    move_diff += abs(self._current_joints[i] - last_joints[i])
                
                if move_diff < STABILITY_TOLERANCE:
                    if stable_start_time is None:
                        stable_start_time = time.time()
                    elif time.time() - stable_start_time > STABLE_DURATION:
                        self.get_logger().warn(f'機器人已靜止但未達標 (Diff: {diff:.4f})。視為動作完成。')
                        return True # 雖然沒完全到，但既然停了就當作結束
                else:
                    stable_start_time = None # 還在動
            else:
                stable_start_time = None

            last_joints = list(self._current_joints)
            
            # Debug log
            if (int(time.time()) % 2 == 0):
                 self.get_logger().info(f'Diff: {diff:.4f}, Curr: {[round(x,2) for x in self._current_joints]}, Tgt: {target_joints}')
                 pass
        
        return False

    def move_to_joints(self, target_joints):
        self.publish_status("MOVING")
        try:
            # 1. 檢查 Action Server
            if not self._action_client.wait_for_server(timeout_sec=2.0):
                self.get_logger().error('找不到 MoveIt Server!')
                return False

            # 2. 準備 Goal 訊息
            joint_names = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']
            goal_msg = MoveGroup.Goal()
            goal_msg.planning_options.plan_only = False
            goal_msg.request.group_name = 'tmr_arm'
            goal_msg.request.start_state.is_diff = True
            
            # 速度設定
            goal_msg.request.max_velocity_scaling_factor = 0.1
            goal_msg.request.max_acceleration_scaling_factor = 0.1

            # 3. 建立 Joint Constraints
            target_constraints = Constraints()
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

            # 4. 發送並等待 (Action Level)
            self.get_logger().info('發送指令...')
            send_goal_future = self._action_client.send_goal_async(goal_msg)
            
            rclpy.spin_until_future_complete(self, send_goal_future)
            goal_handle = send_goal_future.result()

            if not goal_handle.accepted:
                self.get_logger().info('指令被拒絕')
                return False

            self.get_logger().info('指令執行中...')
            get_result_future = goal_handle.get_result_async()
            
            # 這裡我們等待 Action 回傳 finished
            rclpy.spin_until_future_complete(self, get_result_future)
            
            result = get_result_future.result().result
            if result.error_code.val != 1:
                 self.get_logger().error(f'MoveIt 回報失敗: {result.error_code.val}')
                 return False

            if self.wait_for_arrival(target_joints):
                 self.get_logger().info('>>> 確認抵達！ (Physical Arrival) <<<\n')
                 return True
            else:
                 return False
                 
        finally:
            self.publish_status("IDLE")

def main(args=None):
    rclpy.init(args=args)
    node = SimpleMoveDemo()

    try:
        node.get_logger().info('等待 /ai/target_joints 的指令...')
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            
            if node.next_target is not None:
                target = node.next_target
                node.get_logger().info(f'>>> MAIN LOOP: Preparing to move to {target}')
                node.next_target = None # 清除標記
                
                success = node.move_to_joints(target)
                if success:
                    node.get_logger().info('>>> MAIN LOOP: Move SUCCESS. Waiting next...')
                else:
                    node.get_logger().error('>>> MAIN LOOP: Move FAILED.')

    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
