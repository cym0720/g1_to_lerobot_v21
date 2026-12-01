import time
import cv2
import logging
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from a2d_sdk.robot import RobotDds as Robot
from a2d_sdk.robot import CosineCamera as Camera
from ..base_robot import RobotBase
# from copy import copy


class RobotBody(RobotBase):
    def __init__(self, config):
        """Initialize the AgiBot G1 robot body with camera and robot instances.
        
        Args:
            config (dict): Configuration dictionary containing robot and camera settings
        """
        super().__init__(config)
        self.logger = logging.getLogger(__name__) # required for correct logging output
        # Validate the SDK convention before opening either hardware interface.
        self._head_feedback_unit = str(self.config.get('head_feedback_unit', 'degrees')).lower()
        if self._head_feedback_unit not in {'degrees', 'radians'}:
            raise ValueError("head_feedback_unit must be 'degrees' or 'radians'")
        self._cam_names = self.config['camera']['names']
        self._cam_ref = self.config['camera']['ref']
        self._cam_ref_name = self._cam_names[self._cam_ref]
        self._non_ref_cameras = [
            (key, value) for key, value in self._cam_names.items() if key != self._cam_ref
        ]
        workers_config = int(self.config['camera'].get('non_ref_fetch_workers', 2))
        self._non_ref_fetch_workers = workers_config if workers_config > 0 else 2
        self._non_ref_fetch_pool = None

        self.camera = Camera(list(self._cam_names.values()))
        self.robot = Robot()
        self._proprio_funs = [
            (proprio, getattr(self.robot, f'{proprio}_joint_states_nearest'))
            for proprio in self.config['proprio_names']
        ]

        self.current_state = np.zeros(self.action_dim, dtype=np.float32)
        self._obs_state_buffer = np.empty(0, dtype=np.float32)
        self.current_timestamp = 0

        self._rtc = None
        if self.config.get("rtc_sdk_issue", False):
            from client.core.g1_rtc_issue import Issuer
            cv2.setNumThreads(1)
            self._rtc = Issuer(self._rtc_publish, self._rtc_publish_arm,
                               blend_k=int(self.config.get("rtc_boundary_blend_k", 0)))
            self._rtc_state_time = 0
            self._rtc_offset = None
        self.gripper_count = 0
        self.gripper_cmd = [0.0, 0.0]
        self.head_count = 0

        if self._non_ref_cameras and self._non_ref_fetch_workers > 0:
            self._non_ref_fetch_pool = ThreadPoolExecutor(
                max_workers=self._non_ref_fetch_workers,
                thread_name_prefix='agibot-g1-nonref-fetch'
            )

        time.sleep(1)

    def rtc_begin(self):
        if self._rtc is None or time.monotonic_ns() - self._rtc_state_time > 120_000_000:
            raise RuntimeError("no fresh synchronized Rail20 observation")
        return self._rtc.begin()

    def rtc_cursor(self, episode, parent):
        with self._rtc.cv:
            if self._rtc.episode != episode or self._rtc.parent != parent or self._rtc.fault:
                raise RuntimeError(self._rtc.fault or "RTC execution context changed")
            return self._rtc.issued

    def rtc_stop(self):
        if self._rtc is not None:
            self._rtc.stop()

    def rtc_install(self, episode, plan, capture, actions):
        self._rtc.install(episode, plan, capture, actions)

    def _rtc_publish_arm(self, arm_target, endpoint):
        wall = time.time_ns()
        arm, stamp = self.robot.arm_joint_states_nearest(wall)
        measured = np.asarray(arm, dtype=np.float32)
        if (stamp is None or not 0 <= time.time_ns()-int(stamp) <= 150_000_000
                or measured.shape != (14,) or not np.isfinite(measured).all()):
            raise RuntimeError("G1 arm feedback stale or invalid")
        if max(np.max(np.abs(endpoint-measured)), np.max(np.abs(arm_target-measured))) > self.config.rtc_max_joint_delta:
            raise RuntimeError("target exceeds G1 arm tracking envelope")
        self.robot.move_arm(arm_target.tolist())

    def _rtc_publish(self, action):
        if np.any((action[14:16] < 0.) | (action[14:16] > 1.)):
            raise RuntimeError("gripper outside trained closed-fraction range")
        self._rtc_publish_arm(action[:14], action[:14])
        self.robot.move_gripper(action[14:16].tolist())

    def reset_robot(self, *args, **kwargs):
        """Reset is safe in RTC mode: the handler pauses the VLA client first and
        the RTC Issuer is idle, so the observe-only lock must not block homing."""
        locked = self.config.get("rollflow_observe_only", False)
        if locked:
            self.config["rollflow_observe_only"] = False
        try:
            return super().reset_robot(*args, **kwargs)
        finally:
            if locked:
                self.config["rollflow_observe_only"] = True

    def control_robot(self, action):
        """Control the robot arm, gripper, and head based on the given action.
        
        Args:
            action (array-like): Action array containing arm commands (0:14), gripper commands (14:16), and head commands (16:18)
        """
        if self.config.get("rollflow_observe_only", False):
            raise RuntimeError("RollFlow observation mode cannot command the robot")
        action = np.asarray(action)
        segments = {
            name: action[v['start']:v['end']]
            for name, v in self.action_layout.items()
            if v['end'] <= action.size
        }
        if 'arm' in segments:
            self.execute_action({'arm': segments['arm'].tolist()})

        if 'gripper' in segments and self.gripper_count % self.config['gripper_freq'] == 0:
            self.gripper_count = 0
            arr = np.asarray(segments['gripper'], dtype=np.float32)
            # Policy and SDK command both use 0=open, 1=closed.
            arr = np.clip(arr, 0.0, 1.0)
            self.execute_action({self.config['hand_type']: arr.tolist()})
        self.gripper_count += 1

        if 'head' in segments:
            if self.head_count % self.config.get('head_freq', 40) == 0:
                self.head_count = 0
                head_action = segments['head']
                self.execute_action({'head': head_action.tolist()})
            self.head_count += 1
        if 'waist' in segments:
            # RAIL observations/actions store lift in meters; move_waist expects cm.
            waist_action = segments['waist'].copy()
            waist_action[1] *= 100.0
            self.execute_action({'waist': waist_action.tolist()})

        # Count gripper value changes and send gripper command when accumulated changes reach threshold
        # new_gripper_cmd = action[14:16]
        # if abs(new_gripper_cmd[0] - self.gripper_cmd[0]) > 0.75 or abs(new_gripper_cmd[1] - self.gripper_cmd[1]) > 0.75:
        #     self.gripper_count += 1
        # if self.gripper_count > self.config['gripper_freq']:
        #     self.execute_action({self.config['hand_type']: new_gripper_cmd.tolist()})
        #     self.gripper_cmd = new_gripper_cmd
        #     self.gripper_count = 0

    def execute_action(self, data):
        """Execute action interface without strategy.
        
        Args:
            data (dict): Dictionary containing arm and gripper commands
        """
        if self.config.get("rollflow_observe_only", False):
            raise RuntimeError("RollFlow observation mode cannot command the robot")
        if 'arm' in data:
            self.robot.move_arm(data['arm'])
        if 'gripper' in data:
            self.robot.move_gripper(data['gripper'])
        if 'hand_as_gripper' in data:
            self.robot.move_hand_as_gripper(data['hand_as_gripper'])
        if 'head' in data:
            # RAIL head targets are radians; RobotDds.move_head() accepts radians
            # and converts them to the SDK's degree-valued body-pose request.
            self.robot.move_head(data['head'])
        if 'waist' in data:
            self.robot.move_waist(data['waist'])
        if 'body' in data:
            self.robot.move_wbc_waist(data['body'])
        if 'wheel' in data:
            self.robot.move_wheel(data['wheel'][0], data['wheel'][1])
        if 'hand' in data:
            self.robot.move_hand(data['hand'])
    
    def _fetch_nearest_camera(self, camera_key, camera_name, ref_timestamp):
        image, stamp = self.camera.get_image_nearest(camera_name, ref_timestamp)
        return camera_key, image, stamp

    def retrieve_observation(self):
        """Retrieve current observation data including camera images and joint states.

        Returns:
            dict or None: Dictionary containing camera images, joint states, and timestamp. Returns None if no new data is available.
        """
        try:
            result = {'ref_timestamp': None, 'obs.state': None}
            result[f'cam.{self._cam_ref}'] = None
            for key, _ in self._non_ref_cameras:
                result[f'cam.{key}'] = None

            image, ref_timestamp = self.camera.get_latest_image(self._cam_ref_name)
            if self.current_timestamp == ref_timestamp:
                self.logger.debug("Retrieve image, return None.")
                time.sleep(0.01)
                return None

            # self.logger.debug(f'Retrieve image time: {(ref_timestamp - self.current_timestamp) / 1e6: .3f}ms')
            self.current_timestamp = ref_timestamp

            result['ref_timestamp'] = ref_timestamp
            result[f'cam.{self._cam_ref}'] = image[:, :, ::-1]

            stamps = []
            if self._non_ref_fetch_pool is not None:
                future_to_key = {
                    self._non_ref_fetch_pool.submit(self._fetch_nearest_camera, key, value, ref_timestamp): key
                    for key, value in self._non_ref_cameras
                }
                for future in future_to_key:
                    key, image, stamp = future.result()
                    stamps.append(stamp)
                    result[f'cam.{key}'] = image[:, :, ::-1]

            state_size = 0
            for proprio, joint_states_nearest_fun in self._proprio_funs:
                currt_joint_states, stamp = joint_states_nearest_fun(ref_timestamp)
                stamps.append(stamp)
                curr_states = np.asarray(currt_joint_states, dtype=np.float32).ravel()

                # A2D reports gripper feedback in 0..120; RAIL data uses 0..1.
                if proprio == 'gripper':
                    curr_states = np.clip(curr_states / 120.0, 0.0, 1.0)

                # RobotDds 1.5.0 converts head feedback radians to degrees before
                # buffering it. Keep the RAIL/model-facing state in radians.
                if proprio == 'head':
                    if curr_states.size != 2 or not np.isfinite(curr_states).all():
                        raise ValueError(
                            'Expected 2 finite head feedback values'
                        )
                    if self._head_feedback_unit == 'degrees':
                        curr_states = np.deg2rad(curr_states)

                need = state_size + curr_states.size
                if self._obs_state_buffer.size < need:
                    expanded = np.empty(need, dtype=np.float32)
                    expanded[:state_size] = self._obs_state_buffer[:state_size]
                    self._obs_state_buffer = expanded

                self._obs_state_buffer[state_size:need] = curr_states
                state_size = need

            result['obs.state'] = self._obs_state_buffer[:state_size].copy()
            if self.current_state.size < state_size:
                self.current_state = np.zeros(state_size, dtype=np.float32)

            self.current_state[:state_size] = result['obs.state']

            if self._rtc is not None:
                wall = time.time_ns()
                mono = time.monotonic_ns()
                offset = wall - mono
                stable = self._rtc_offset is None or abs(offset-self._rtc_offset) < 2_000_000
                self._rtc_offset = offset
                age = wall-int(ref_timestamp)
                # Align the freshness gate with the protocol delay budget (<=C policy steps
                # = 333 ms); 120 ms rejected most frames at 17 fps / 20 ms image cost.
                if stable and 0 <= age < 300_000_000 and all(t is not None for t in stamps):
                    skew = max(abs(int(t)-int(ref_timestamp)) for t in stamps)
                    state = result['obs.state']
                    # Two policy steps of stamp skew tolerated (cameras are not hardware-synced).
                    if len(stamps) == 6 and skew <= 2 * self._rtc.period and state.shape == (20,) and np.isfinite(state).all():
                        self._rtc_state_time = mono-age
                        snap = self._rtc.snapshot(self._rtc_state_time)
                        if snap is not None:
                            result['g1_rtc_sample'] = dict(snap, skew_ms=skew/1e6)
            return result
        except Exception as e:
            self.logger.warning("retrieve_observation failed: %s", e, exc_info=True)
            return None

    def close(self):
        """Close and shutdown the robot and camera connections.
        
        This method properly releases all hardware resources.
        """
        if self._non_ref_fetch_pool is not None:
            self._non_ref_fetch_pool.shutdown(wait=True)
            self._non_ref_fetch_pool = None

        if self._rtc is not None:
            self._rtc.close()
        self.camera.close()
        self.robot.shutdown()
        print('close robot')

    def load_action_data(self, parquet_path, key="action"):
        """ read specific data from parquet file

        Args:
            parquet_path: the parquet file path 
            key: key of data, for example, action, observation.state
        """
        # read parquet file
        df = pd.read_parquet(parquet_path)
        data = df[key].tolist()
        # process data of dexterous hand to gripper format
        processed_data = []
        for idx, ele in enumerate(data):
            if 'hand' in self.config['hand_type']:
                data_temp = np.zeros(20)
                data_temp[:14] = ele[:14]
                left_hand = ele[15:19].mean()
                if left_hand > 0.1:
                    left_hand = 1.0
                right_hand = ele[20:23].mean()
                if right_hand < 0.1:
                    right_hand = 0
                data_temp[14] = left_hand
                data_temp[15] = right_hand
                processed_data.append(data_temp)
            else:
                processed_data.append(ele)
        return processed_data

    def default_replay_trajectories(self, parquet_path, accelerate:bool=True, accelerate_times: int=2):
        trajs = self.load_action_data(parquet_path=parquet_path)
        if not accelerate:
            accelerate_times = 1
        for idx, traj in enumerate(trajs):
            if idx % accelerate_times == 0:
                self.execute_action({'arm': traj[0:14].tolist()})
                self.execute_action({self.config['hand_type']: traj[14:16].tolist()})
                time.sleep(0.05)

    def replay_trajectories(self, parquet_path, use_default: bool=True, accelerate:bool=True, accelerate_times: int=2, exclude_path=['place'], progress_fn=None):
        """replay trajectory based on teleoperation data"""
        try:
            if 'hand' in self.config['hand_type']:
                use_default = False

            if use_default:
                self.default_replay_trajectories(parquet_path=parquet_path, accelerate=accelerate, accelerate_times=accelerate_times)
            else:
                trajs = self.load_action_data(parquet_path=parquet_path)
                for ele in exclude_path:
                    if ele in parquet_path:
                        accelerate = False
                for idx, traj in enumerate(trajs):
                    if progress_fn is not None:
                        progress_fn(idx, len(trajs), traj)

                    if accelerate:
                        if idx % accelerate_times == 0:
                            self.execute_action({'arm': traj[0:14].tolist()})
                            if 'place_fruit' in parquet_path and idx < len(trajs)-30 and idx > 200:
                                traj[14] = 1.0
                                traj[15] = 0.0
                            self.execute_action({self.config['hand_type']: traj[14:16].tolist()})
                            time.sleep(0.05)
                    else:
                        self.execute_action({'arm': traj[0:14].tolist()})
                        if 'place_fruit' in parquet_path and idx < len(trajs)-30 and idx > 200:
                            traj[14] = 1.0
                            traj[15] = 0.0
                        self.execute_action({self.config['hand_type']: traj[14:16].tolist()})
                        time.sleep(0.05)
        except Exception as e:
            print(f"Replay {parquet_path} failed, error: {e}")

if __name__ == '__main__':
    from conf.robots_conf import get_robots_config
    config = get_robots_config()
    robot = RobotBody(config)
    try:
        while True:
            result = robot.retrieve_observation()
            if result is None:
                continue
            for key, value in result.items():
                if 'cam.' not in key:
                    continue
                if 'depth.' in key:
                    img_depth_norm = cv2.normalize(value, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                    img_show = cv2.applyColorMap(img_depth_norm, cv2.COLORMAP_JET)
                else:
                    img_show = cv2.cvtColor(value, cv2.COLOR_RGB2BGR)
                cv2.imshow(key, img_show)
                cv2.waitKey(1)
    except KeyboardInterrupt:
        robot.close()
