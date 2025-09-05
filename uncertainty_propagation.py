import pandas as pd
import numpy as np

class UncertaintyPropagation:
    def __init__(self, filename):
        """
        Initialize with data from an Excel file.
        :param filename: path to the Excel file with sample data
        """
        self.data = pd.read_excel(filename)
        self.means = self.data.mean()
        self.stds = self.data.std(ddof=1)  # sample std deviation

    def _numerical_derivative(self, func, var_name, step=1e-6):
        """
        Compute numerical partial derivative of func with respect to var_name.
        :param func: function to evaluate
        :param var_name: variable name (string, must match Excel column)
        :param step: finite difference step
        :return: partial derivative evaluated at the mean values
        """
        values = self.means.to_dict()

        # baseline
        f0 = func(**values)

        # perturb variable
        values[var_name] += step
        f1 = func(**values)

        return (f1 - f0) / step

    def propagate(self, func):
        """
        Calculate function mean value and combined uncertainty using 
        Gauss' law of error propagation.
        :param func: function that accepts named arguments matching the Excel columns
        :return: (f_mean, combined_uncertainty)
        """
        values = self.means.to_dict()
        f_mean = func(**values)

        # error propagation formula
        u_squared = 0.0
        for var in self.data.columns:
            df_dvar = self._numerical_derivative(func, var)
            u_squared += (df_dvar * self.stds[var]) ** 2

        return f_mean, np.sqrt(u_squared)
