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
    timestamp: float = 0.


@dataclass
class LowState:
    time: float
    q: np.ndarray
    qd: np.ndarray
    quat: np.ndarray  # wxyz
    gyro: np.ndarray  # pelvis-frame angular velocity (rad/s), SDK2 imu_state.gyroscope
    torque: np.ndarray
    reset_id: int = 0
    depth: DepthFrame | None = None  # sent at policy rate only
    sequence: int = 0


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
