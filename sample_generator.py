import pandas as pd
import numpy as np

class SampleGenerator:
    def __init__(self, n=30, seed=None):
        """
        Initialize the sample generator.
        :param n: number of samples
        :param seed: random seed for reproducibility
        """
        self.n = n
        if seed is not None:
            np.random.seed(seed)
        self.variables = {}

    def add_variable(self, name, distribution="normal", **kwargs):
        """
        Add a random variable.
        :param name: column name in the Excel file
        :param distribution: type of distribution ("normal", "uniform", "constant")
        :param kwargs: distribution parameters
            - normal: loc (mean), scale (std dev)
            - uniform: low (min), high (max)
            - constant: value
        """
        if distribution == "normal":
            data = np.random.normal(
                loc=kwargs.get("loc", 0),
                scale=kwargs.get("scale", 1),
                size=self.n
            )
        elif distribution == "uniform":
            data = np.random.uniform(
                low=kwargs.get("low", 0),
                high=kwargs.get("high", 1),
                size=self.n
            )
        elif distribution == "constant":
            data = np.full(self.n, kwargs.get("value", 0))
        else:
            raise ValueError(f"Distribution '{distribution}' not supported.")
        
        self.variables[name] = data

    def generate_excel(self, filename="samples.xlsx"):
        """
        Generate an Excel file with all variables.
        :param filename: name of the output Excel file
        :return: pandas DataFrame
        """
        if not self.variables:
            raise ValueError("No variables have been defined.")
        
        df = pd.DataFrame(self.variables)
        df.to_excel(filename, index=False)
        print(f"File '{filename}' generated with {self.n} samples.")
        return df
