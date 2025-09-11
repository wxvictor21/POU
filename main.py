from uncertainty_tools import SampleGenerator, UncertaintyPropagation

def main():
    gen = SampleGenerator(n_samples=50, seed=42)
    gen.add_variable("A", distribution="normal", loc=10.0, scale=0.5)
    gen.add_variable("B", distribution="normal", loc=20.0, scale=1.0)
    gen.add_variable("C", distribution="uniform", low=5.0, high=15.0)
    gen.add_variable("D", distribution="normal", loc=0.5, scale=0.1)
    gen.add_variable("E", distribution="normal", loc=100.0, scale=5.0)
    gen.add_variable("F", distribution="uniform", low=-2.0, high=2.0)
    excel_file = "samples.xlsx"
    gen.generate_excel(excel_file, include_stats_sheet=True)

    up = UncertaintyPropagation(excel_file)
    stats = up.per_variable_stats()
    print("\nPer-variable statistics:")
    print(stats)

    M_all, u_all = up.mean_of_means()
    print(f"\nMean of means (all variables): {M_all:.6g} ± {u_all:.6g}")

    subset_results = up.all_subset_uncertainties(max_subset_size=3)
    print("\nSubset uncertainties (subset -> mean ± u):")
    for comb, (m, u) in list(subset_results.items())[:20]:
        print(f"{comb} -> {m:.6g} ± {u:.6g}")


if __name__ == "__main__":
    main()
