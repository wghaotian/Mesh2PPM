import numpy as np


class EarlyStopping():
    def __init__(self, method, max_epochs = 500, patience = 4, min_slope = 0, min_delta = -0.01):
        self._max_epochs = max_epochs
        self._patience = patience
        self._min_slope = min_slope
        self._min_delta = min_delta
        self._active = True

        if method == "min":
            self._evaluate = self.min_method
        elif method == "linReg":
            self._evaluate = self.linReg_method
        elif method == "":
            self._active = False
        else:
            raise ValueError(f"Early Stopping has no {method} method!")
       
    def active(self):
        return self._active
    
    def linReg_coef(self, y):
        # number of observations/points
        n = self._patience
        x = np.arange(n)
        # mean of x and y vector
        m_x = np.mean(x)
        m_y = np.mean(y)
        # calculating cross-deviation and deviation about x
        SS_xy = np.sum(y*x) - n*m_y*m_x
        SS_xx = np.sum(x*x) - n*m_x*m_x
        # calculating regression slope
        k = SS_xy / SS_xx
        return k
   

    def linReg_method(self,loss_history):
        k = self.linReg_coef(loss_history[-self._patience:])
        if k >= self._min_slope:
            print("Early Stop Callback because of convergence")
            return True
        return False

    def min_method(self,loss_history):
        #Tensorflow version (stop when not falling anymore)
        consecutive_diff = np.diff(loss_history[-self._patience:])
        if all(consecutive_diff > self._min_delta):
            print("Early Stop Callback because of convergence")
            return True
        return False
        
    def evaluate(self,loss_history):
        if len(loss_history)*self._patience > self._max_epochs:
            print("Early Stop Callback because of exceeding max iteration")
            return True
        if len(loss_history) > self._patience:
            return self._evaluate(loss_history)
        return False
            