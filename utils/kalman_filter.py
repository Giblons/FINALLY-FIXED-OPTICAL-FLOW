"""
utils/kalman_filter.py — 6-DOF Constant-Acceleration Kalman Filter.

Fuses low-frequency absolute locks (map matches) and high-frequency relative
updates (visual odometry) smoothly.
"""

import logging
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)

class PositionKalmanFilter:
    """
    6-DOF Constant-Acceleration Kalman Filter for lat/lon state tracking.
    State vector x: [lat, lon, v_lat, v_lon, a_lat, a_lon].T
    
    Dynamically adjusts measurement covariance R based on SuperGlue/Fallback matching confidence.
    """
    def __init__(self, init_lat: float, init_lon: float, dt: float = 0.1):
        self.dt = dt
        # State vector
        self.x = np.array([init_lat, init_lon, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        
        # State covariance
        self.P = np.eye(6, dtype=np.float64) * 1e-4
        
        # Transition matrix F (Constant Acceleration model)
        self.F = np.eye(6, dtype=np.float64)
        self.F[0, 2] = dt; self.F[0, 4] = 0.5 * dt**2
        self.F[1, 3] = dt; self.F[1, 5] = 0.5 * dt**2
        self.F[2, 4] = dt
        self.F[3, 5] = dt
        
        # Process noise covariance Q
        # Small process noise on position, larger on acceleration adjustments
        self.Q = np.diag([1e-9, 1e-9, 1e-7, 1e-7, 1e-5, 1e-5])

    def predict(self, dt: Optional[float] = None):
        """Propagate state forward using the motion model."""
        if dt is not None and dt > 0:
            self.dt = dt
            self.F[0, 2] = dt; self.F[0, 4] = 0.5 * dt**2
            self.F[1, 3] = dt; self.F[1, 5] = 0.5 * dt**2
            self.F[2, 4] = dt
            self.F[3, 5] = dt
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update_absolute(self, lat: float, lon: float, confidence: float):
        """
        Update state using absolute map lock.
        R (measurement noise) scales inversely with confidence.
        """
        # Measurement matrix H_meas (extracts position)
        H_meas = np.zeros((2, 6), dtype=np.float64)
        H_meas[0, 0] = 1.0
        H_meas[1, 1] = 1.0
        
        z = np.array([lat, lon], dtype=np.float64)
        
        # Adjust R based on confidence
        # A confidence of 1.0 yields low variance (1e-8 rad ~ 1m)
        # A confidence of 0.38 yields high variance
        base_var = 1e-8 / max(0.01, confidence)
        R = np.eye(2) * base_var
        
        # Kalman gain computation
        S = H_meas @ self.P @ H_meas.T + R
        try:
            K = self.P @ H_meas.T @ np.linalg.inv(S)
            # Update state and covariance
            y = z - H_meas @ self.x
            self.x = self.x + K @ y
            self.P = (np.eye(6) - K @ H_meas) @ self.P
        except np.linalg.LinAlgError:
            logger.warning("Kalman update_absolute: singular covariance matrix S.")

    def update_velocity(self, vel_lat: float, vel_lon: float, var: float = 1e-6):
        """
        Update state using Visual Odometry velocity outputs.
        """
        H_vel = np.zeros((2, 6), dtype=np.float64)
        H_vel[0, 2] = 1.0
        H_vel[1, 3] = 1.0
        
        z = np.array([vel_lat, vel_lon], dtype=np.float64)
        R = np.eye(2) * var
        
        S = H_vel @ self.P @ H_vel.T + R
        try:
            K = self.P @ H_vel.T @ np.linalg.inv(S)
            y = z - H_vel @ self.x
            self.x = self.x + K @ y
            self.P = (np.eye(6) - K @ H_vel) @ self.P
        except np.linalg.LinAlgError:
            logger.warning("Kalman update_velocity: singular covariance matrix S.")

    @property
    def position(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])
