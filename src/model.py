from pathlib import Path

import sympy as sp
from dataclasses import dataclass
from dataclasses_json import dataclass_json
import json

@dataclass_json
@dataclass
class Model:
    j_pend: float
    m_pend: float
    j_flywheel: float
    l_com: float
    g: float
    b_alpha: float
    b_theta: float  

    def __post_init__(self):
        # angle of the pendulum and flywheel
        self.theta, self.alpha = sp.symbols('theta alpha')
        # angular velocity of the pendulum and flywheel
        self.theta_dot, self.alpha_dot = sp.symbols('theta_dot alpha_dot')
        # Disturbance torque
        self.tau_d = sp.symbols('tau_d')
        # Control torque
        self.tau_w = sp.symbols('tau_w')

    @classmethod
    def from_config(cls, file_path: Path) -> 'Model':
        """Load model parameters from a JSON file."""
        with open(file_path, 'r') as f:
            data = json.load(f)
        return cls.schema().loads(json.dumps(data))

    def equations_of_motion(self) -> tuple[sp.Expr, sp.Expr]:
        """Return the equations of motion for theta and alpha."""

        # Angular acceleration of the pendulum w.r.t origin (pivot) in the inertial frame

        theta_ddot = (
            self.m_pend * self.l_com * self.g / self.j_pend
        ) * sp.sin(self.theta)
        theta_ddot -= (self.b_theta / self.j_pend) * self.theta_dot
        theta_ddot += (self.b_alpha / self.j_pend) * self.alpha_dot
        theta_ddot += (1 / self.j_pend) * self.tau_d
        theta_ddot -= (1 / self.j_pend) * self.tau_w
        
        # Angular acceleration of the flywheel w.r.t. the pendulum in the inertial frame
        alpha_ddot = -(
            self.m_pend * self.l_com * self.g / self.j_pend
        ) * sp.sin(self.theta)
        alpha_ddot += (self.b_theta / self.j_pend) * self.theta_dot
        alpha_ddot -= ((self.j_pend + self.j_flywheel) / (self.j_pend * self.j_flywheel)) * self.b_alpha * self.alpha_dot
        alpha_ddot -= (1 / self.j_pend) * self.tau_d
        alpha_ddot += ((self.j_pend + self.j_flywheel) / (self.j_pend * self.j_flywheel)) * self.tau_w

        return sp.simplify(theta_ddot), sp.simplify(alpha_ddot)
    def dynamics(self) -> sp.Matrix:
        """Return the state-space representation of the system."""
        theta_ddot, alpha_ddot = self.equations_of_motion()

        return sp.Matrix([
            self.theta_dot,
            self.alpha_dot,
            theta_ddot,
            alpha_ddot
        ])
    def linearized_equations(self):
        f = self.dynamics()

        x = sp.Matrix([
            self.theta,
            self.alpha,
            self.theta_dot,
            self.alpha_dot
        ])

        A = f.jacobian(x)

        return sp.simplify(A)