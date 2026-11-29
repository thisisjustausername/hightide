"""
Collection of loss functions for the optimizer.
"""

def mse(pred, true):
    '''
    ((pred - true) ** 2).mean()
    Differentiable Mean Squared Error loss function.
    '''
    return ((pred - true) ** 2).mean()

def mae(pred, true):
    '''
    (pred - true).abs().mean()
    Piecewise differentiable Mean Absolute Error loss function.
    '''
    return (pred - true).abs().mean()
