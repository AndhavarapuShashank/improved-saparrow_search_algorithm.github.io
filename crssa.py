import numpy as np
import json
import matplotlib.pyplot as plt

# === Benchmark Functions ===
def sphere(x): return np.sum(x ** 2)
def rastrigin(x): return 10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))
def ackley(x): return -20 * np.exp(-0.2 * np.sqrt(np.mean(x ** 2))) - np.exp(np.mean(np.cos(2 * np.pi * x))) + 20 + np.e
BENCHMARKS = {"sphere": sphere, "rastrigin": rastrigin, "ackley": ackley}

# === Normal Cloud Generator ===
def normal_cloud_generator(Ex, En, He, size):
    En0 = np.random.normal(En, He, size)
    return np.random.normal(Ex, En0, size)

# === CRSSA Algorithm ===
def CRSSA(func, dim, bounds, pop_size=30, iterations=100):
    lb, ub = bounds
    ST, p1, p2, He = 0.8, 0.2, 0.2, 1e-10
    Enmax = (ub - lb) / 4

    # Initialize population
    population = np.random.uniform(lb, ub, (pop_size, dim))
    fitness = np.apply_along_axis(func, 1, population)
    best_idx = np.argmin(fitness)
    best_solution, best_fitness = population[best_idx], fitness[best_idx]
    history = []

    for t in range(iterations):
        En = max(Enmax * ((iterations - t) / iterations) ** 2, 1e-8)  # Dynamic En
        sort_idx = np.argsort(fitness)
        population, fitness = population[sort_idx], fitness[sort_idx]
        best, worst = population[0], population[-1]

        # Producers update
        for i in range(int(p1 * pop_size)):
            R2 = np.random.rand()
            if R2 < ST:
                population[i] = normal_cloud_generator(population[i], En, He, dim)
            else:
                population[i] += np.random.randn(dim)

        # Followers update
        for i in range(int(p1 * pop_size), pop_size):
            if i < pop_size // 2:
                population[i] = normal_cloud_generator(best, En, He, dim)
            else:
                A = np.sign(np.random.randn(dim))
                population[i] += np.abs(population[i] - best) * A

        # Scouters (vigilantes)
        for i in range(int(p2 * pop_size)):
            idx = np.random.randint(0, pop_size)
            f_i = fitness[idx]
            if f_i > best_fitness:
                population[idx] = best + np.random.randn() * np.abs(population[idx] - best)
            elif f_i == best_fitness:
                K = np.random.uniform(-1, 1)
                population[idx] += K * (population[idx] - worst) / (f_i - np.max(fitness) + 1e-8)

        # Fitness update
        fitness = np.apply_along_axis(func, 1, population)
        if np.min(fitness) < best_fitness:
            best_idx = np.argmin(fitness)
            best_solution, best_fitness = population[best_idx], fitness[best_idx]

        history.append(best_fitness)

    return best_solution, best_fitness, history

# === Plotting Convergence ===
def plot_convergence(history):
    plt.plot(history, label="Best Fitness")
    plt.xlabel("Iterations")
    plt.ylabel("Fitness")
    plt.title("CRSSA Convergence")
    plt.legend()
    plt.show()

# === JSON Input/Output ===
def load_json(filename):
    with open(filename, "r") as f:
        return json.load(f)

def save_output(filename, data):
    with open(filename, "w") as f:
        json.dump(data, f, indent=4)

# === Example Run ===
if __name__ == "__main__":
    # Load parameters from JSON
    input_params = {
        "function": "sphere",
        "dimensions": 30,
        "bounds": [-100, 100],
        "population_size": 30,
        "iterations": 100
    }

    # Run algorithm
    best_sol, best_fit, history = CRSSA(
        BENCHMARKS[input_params["function"]],
        input_params["dimensions"],
        tuple(input_params["bounds"]),
        input_params["population_size"],
        input_params["iterations"]
    )

    # Save results
    output_data = {"Best Solution": best_sol.tolist(), "Best Fitness": best_fit}
    save_output("output.json", output_data)

    # Print and plot results
    print(json.dumps(output_data, indent=4))
    plot_convergence(history)