import control as ct
from src.model import Model
import numpy as np
def build_plant(model: Model) -> ct.NonlinearIOSystem:
    """Build the reaction wheel pendulum plant model

    Args:
        Symbolic model of the system with equation generator functions
    Returns:
        ct plant io nonlinear system
    """
    _, f_func = model.dynamics()

    def deriv(t, x, u, params):
        
        return f_func(x, u)
    
    def output(t, x, u, params):
        return x
    plant = ct.NonlinearIOSystem(
        deriv, output, 
        inputs=('u'), outputs=('theta', 'alpha', 'theta_dot', 'alpha_dot'),
        states=('theta', 'alpha', 'theta_dot', 'alpha_dot'), name='plant',

    )

    return plant 
    
def build_controller(model: Model) -> ct.NonlinearIOSystem:
    def deriv(t, x, u, params):

        return []
    
    def output(t, x, u, params):
        K=np.array([-169.17754223,   -0.31622777,  -23.31261959,   -1.43114089])
        return  np.clip(-K @ u, -12, 12)
    controller = ct.NonlinearIOSystem(
    deriv, output, 
    inputs=('theta', 'alpha', 'theta_dot', 'alpha_dot'), outputs=('u'),
    states=(), name='controller',
    )
    return controller

def build_closed_loop(model: Model):
    plant = build_plant(model)
    controller = build_controller(model)

    closed_loop = ct.interconnect(
        [plant, controller],
        connections=[
            ['controller.theta', 'plant.theta'],
            ['controller.alpha', 'plant.alpha'],
            ['controller.theta_dot', 'plant.theta_dot'],
            ['controller.alpha_dot', 'plant.alpha_dot'],

            ['plant.u', 'controller.u'],
        ],
        inplist=[],   # no external input
        outlist=['plant.theta', 'plant.alpha', 'plant.theta_dot', 'plant.alpha_dot', 'controller.u'],
        name='closed_loop',

    )

    return closed_loop