from dataclasses import dataclass, field

import numpy as np


@dataclass
class ContactState:
    left_foot: bool = False
    right_foot: bool = False
    left_wrist: bool = False
    right_wrist: bool = False


@dataclass
class DepthFrame:
    image: np.ndarray
    box_visible: bool = False
    table_visible: bool = False
    box_height: float = 0.
    box_range: float = 0.
    place_table_height: float = 0.
    place_table_range: float = 0.
    pickup_visible: bool = False
    # Simulated surface height under the box center, even when occluded.
    support_height: float = 0.
    box_half_height: float = 0.


@dataclass
class LowState:
    time: float
    q: np.ndarray
    qd: np.ndarray
    quat: np.ndarray  # wxyz
    gyro: np.ndarray  # pelvis-frame angular velocity (rad/s), SDK2 imu_state.gyroscope
    pelvis_z: float
    gantry: str
    contacts: ContactState
    torque: np.ndarray
    depth: DepthFrame | None = None  # sent at policy rate only


def zeros():
    return np.zeros(29)


@dataclass
class LowCmd:
    q_des: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    dq_des: np.ndarray = field(default_factory=zeros)
    tau_ff: np.ndarray = field(default_factory=zeros)


@dataclass
class SimControlMsg:
    key: str
