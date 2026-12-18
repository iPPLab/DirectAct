import numpy as np

def policy_input(raw,instruction):
 from openpi_client import image_tools
 from robosuite.utils.transform_utils import quat2axisangle
 state=np.concatenate([raw['robot0_eef_pos'],quat2axisangle(raw['robot0_eef_quat']),raw['robot0_gripper_qpos']]).astype(np.float32)
 return {'observation/image':image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(raw['agentview_image'][::-1,::-1]),224,224)), 'observation/wrist_image':image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(raw['robot0_eye_in_hand_image'][::-1,::-1]),224,224)),'observation/state':state,'prompt':instruction}

def simulator_action(action):
 action=np.asarray(action,dtype=np.float64).copy();assert action.shape==(7,) and np.isfinite(action).all();action[-1]=np.sign(action[-1]);return action
