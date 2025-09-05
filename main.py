from sample_generator import SampleGenerator
from uncertainty_propagation import UncertaintyPropagation

def my_function(x, y, z):
    # Example function: f(x,y,z) = x * y / z
    return x * y / z

def main():
    # Step 1: Generate Excel with samples
    gen = SampleGenerator(n=50, seed=42)
    gen.add_variable("x", distribution="normal", loc=10, scale=0.5)
    gen.add_variable("y", distribution="normal", loc=20, scale=1.0)
    gen.add_variable("z", distribution="uniform", low=5, high=15)
    gen.generate_excel("samples.xlsx")

    # Step 2: Propagate uncertainties
    up = UncertaintyPropagation("samples.xlsx")
    f_mean, u_combined = up.propagate(my_function)

    print("Function mean value:", f_mean)
    print("Combined uncertainty:", u_combined)

if __name__ == "__main__":
    main()
