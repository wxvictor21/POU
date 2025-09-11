import pandas as pd
import numpy as np
from itertools import combinations
from typing import List, Tuple, Dict, Optional

class SampleGenerator:
    """
    Generate random samples and export to Excel.
    Supports 'normal' (loc, scale), 'uniform' (low, high), and 'constant'.
    """
    def __init__(self, n_samples: int = 50, seed: Optional[int] = None):
        self.n_samples = n_samples
        self.rng = np.random.default_rng(seed)
        self.vars = []

    def add_variable(self, name: str, distribution: str = "normal", **params):
        self.vars.append((name, distribution, params))

    def _sample_one(self, distribution: str, params: dict):
        if distribution == "normal":
            loc = params.get("loc", 0.0)
            scale = params.get("scale", 1.0)
            return self.rng.normal(loc=loc, scale=scale, size=self.n_samples)
        elif distribution == "uniform":
            low = params.get("low", 0.0)
            high = params.get("high", 1.0)
            return self.rng.uniform(low=low, high=high, size=self.n_samples)
        elif distribution == "constant":
            val = params.get("value", 0.0)
            return np.full(self.n_samples, val)
        else:
            raise ValueError(f"Unknown distribution: {distribution}")

    def generate_dataframe(self) -> pd.DataFrame:
        data = {}
        for name, dist, params in self.vars:
            data[name] = self._sample_one(dist, params)
        return pd.DataFrame(data)

    def generate_excel(self, filename: str, include_stats_sheet: bool = True):
        df = self.generate_dataframe()
        if include_stats_sheet:
            stats = pd.DataFrame({
                "mean": df.mean(),
                "std(ddof=1)": df.std(ddof=1),
                "n": df.count(),
                "sem": df.std(ddof=1) / np.sqrt(df.count())
            })
        with pd.ExcelWriter(filename, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="samples", index=False)
            if include_stats_sheet:
                stats.to_excel(writer, sheet_name="stats")
        print(f"Excel generated: {filename}")


class UncertaintyPropagation:
    """
    Compute means, uncertainties of the means (SEM), mean-of-means,
    and uncertainty propagation for subsets.
    """
    def __init__(self, filename: str):
        self.data = pd.read_excel(filename, sheet_name="samples")
        self.cols = list(self.data.columns)
        self.means = self.data.mean()
        self.stds = self.data.std(ddof=1).fillna(0.0)
        self.ns = self.data.count()
        self.sems = self.stds / np.sqrt(self.ns.replace(0, np.nan))

    def per_variable_stats(self) -> pd.DataFrame:
        df = pd.DataFrame({
            "mean": self.means,
            "std(ddof=1)": self.stds,
            "n": self.ns,
            "sem": self.sems
        })
        return df

    def mean_of_means(self, subset: Optional[List[str]] = None) -> Tuple[float, float]:
        if subset is None:
            subset = self.cols
        k = len(subset)
        if k == 0:
            raise ValueError("Empty subset")
        means_subset = self.means[subset]
        sems_subset = self.sems[subset].fillna(0.0)
        M = means_subset.mean()
        u_M = np.sqrt((sems_subset ** 2).sum()) / k
        return float(M), float(u_M)

    def all_subset_uncertainties(self, max_subset_size: Optional[int] = None
                                ) -> Dict[Tuple[str, ...], Tuple[float, float]]:
        cols = self.cols
        n = len(cols)
        if max_subset_size is None:
            if n <= 12:
                max_subset_size = n
            else:
                max_subset_size = 3
                print(f"Warning: {n} variables; limiting subset size to 3.")
        results = {}
        for r in range(1, max_subset_size + 1):
            for comb in combinations(cols, r):
                M, u = self.mean_of_means(list(comb))
                results[comb] = (M, u)
        return results

    def propagate_function_at_means(self, func, step: float = 1e-6) -> Tuple[float, float]:
        values = self.means.to_dict()
        f0 = func(**values)
        u_sq = 0.0
        for var in self.cols:
            h = step if abs(values[var]) < 1e-3 else step * max(1.0, abs(values[var]))
            values_pert = values.copy()
            values_pert[var] += h
            f1 = func(**values_pert)
            df_dvar = (f1 - f0) / h
            u_i = self.sems[var] if not np.isnan(self.sems[var]) else 0.0
            u_sq += (df_dvar * u_i) ** 2
        return float(f0), float(np.sqrt(u_sq))
