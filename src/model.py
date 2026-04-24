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
    m_gain: float
    m_damping: float

    def __post_init__(self):
        # angle of the pendulum and flywheel
        self.theta, self.alpha = sp.symbols('theta alpha')
        # angular velocity of the pendulum and flywheel
        self.theta_dot, self.alpha_dot = sp.symbols('theta_dot alpha_dot')
        # Disturbance torque
        self.tau_d = 0. #sp.symbols('tau_d')
        # Control torque
        self.u = sp.symbols('u')
        self.theta_ddot, self.alpha_ddot =self.generate_equations_of_motion()

    @classmethod
    def from_config(cls, file_path: Path) -> 'Model':
        """Load model parameters from a JSON file."""
        with open(file_path, 'r') as f:
            data = json.load(f)
        return cls.schema().loads(json.dumps(data))

    def generate_equations_of_motion(self) -> tuple[sp.Expr, sp.Expr]:
        """Return the equations of motion for theta and alpha."""

        # Motor dynamics

        tau_w = self.m_gain * self.u - self.m_damping * self.alpha_dot
        
        # Angular acceleration of the pendulum w.r.t origin (pivot) in the inertial frame
 
        theta_ddot = (
            self.m_pend * self.l_com * self.g / self.j_pend
        ) * sp.sin(self.theta)
        theta_ddot -= (self.b_theta / self.j_pend) * self.theta_dot
        theta_ddot += (self.b_alpha / self.j_pend) * self.alpha_dot
        theta_ddot += (1 / self.j_pend) * self.tau_d
        theta_ddot -= (1 / self.j_pend) * tau_w
        
        # Angular acceleration of the flywheel w.r.t. the pendulum in the inertial frame
        alpha_ddot = -(
            self.m_pend * self.l_com * self.g / self.j_pend
        ) * sp.sin(self.theta)
        alpha_ddot += (self.b_theta / self.j_pend) * self.theta_dot
        alpha_ddot -= ((self.j_pend + self.j_flywheel) / (self.j_pend * self.j_flywheel)) * self.b_alpha * self.alpha_dot
        alpha_ddot -= (1 / self.j_pend) * self.tau_d
        alpha_ddot += ((self.j_pend + self.j_flywheel) / (self.j_pend * self.j_flywheel)) * tau_w

        return sp.simplify(theta_ddot), sp.simplify(alpha_ddot)
    
    def dynamics(self) -> sp.Lambda:
        """Return the state-space representation of the system."""

        f = sp.Matrix([
            self.theta_dot,
            self.alpha_dot,
            self.theta_ddot,
            self.alpha_ddot
        ])

        x = sp.Matrix([
            self.theta,
            self.alpha,
            self.theta_dot,
            self.alpha_dot
        ])

        u = sp.Matrix([self.u])
        func = sp.lambdify(
            (x, u),
            f,
            modules="numpy"
        )
        return f, func

    def linearized_equations(self):

        f = sp.Matrix([
            self.theta_dot,
            self.alpha_dot,
            self.theta_ddot,
            self.alpha_ddot
        ])

        x = sp.Matrix([
            self.theta,
            self.alpha,
            self.theta_dot,
            self.alpha_dot
        ])

        u = sp.Matrix([self.u])
        A = f.jacobian(x)
        B = f.jacobian(u)

        A = sp.simplify(A)
        B = sp.simplify(B)

        A_func = sp.lambdify((x, u), A, modules="numpy")
        B_func = sp.lambdify((x, u), B, modules="numpy")
        return A, B, A_func, B_func