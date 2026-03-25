import random
import numpy as np
from sklearn.model_selection import train_test_split
from svr_model import train_svr 
from preprocessing import denormalize_y

def genetic_algorithm(
    X_train, y_train, X_test, y_test, bounds,
    scaler_y=None,
    population_size=50,
    n_generations=100,
    crossover_rate=0.8,
    mutation_rate=0.1,
    selection_rate=0.5,
    seed=42,
    warm_start_params=None
):
    # Genetic Algorithm untuk optimasi parameter SVR (C, epsilon, gamma)
    random.seed(seed)
    np.random.seed(seed)

    # Fungsi objektif: hitung metrik dan fitness
    def objective(params):
        C, epsilon, gamma = params
        _, _, metrics_scaled, metrics_real, _ = train_svr(
            X_train, y_train, X_test, y_test,
            C=C, epsilon=epsilon, gamma=gamma,
            scaler_y=scaler_y
        )
        # Gunakan metrik real jika tersedia
        if metrics_real is None:
            rmse = metrics_scaled["RMSE"]
            mae = metrics_scaled["MAE"]
            mape = metrics_scaled["MAPE"]
        else:
            rmse = metrics_real["RMSE"]
            mae = metrics_real["MAE"]
            mape = metrics_real["MAPE"]

        fitness = 1 / (1 + rmse)
        return rmse, mae, mape, fitness

    # Inisialisasi populasi (random + warm start)
    def initialize_population(size, bounds, warm_start=None):
        population = []
        
        # Jika ada warm start, masukkan ke populasi awal
        if warm_start is not None:
            # Pastikan warm start dalam bounds
            warm_start_clipped = []
            for i, (val, bound) in enumerate(zip(warm_start, bounds)):
                warm_start_clipped.append(np.clip(val, bound[0], bound[1]))
            population.append(warm_start_clipped)
            
            # Variasi di sekitar warm start (25% populasi)
            n_warm_variants = max(1, int(size * 0.25))
            for _ in range(n_warm_variants):
                variant = []
                for i, (val, bound) in enumerate(zip(warm_start_clipped, bounds)):
                    range_size = bound[1] - bound[0]
                    noise = np.random.normal(0, range_size * 0.05)
                    variant.append(np.clip(val + noise, bound[0], bound[1]))
                population.append(variant)
        
        # Isi sisa populasi dengan random
        while len(population) < size:
            individual = []
            for bound in bounds:
                individual.append(random.uniform(bound[0], bound[1]))
            population.append(individual)
        
        return np.array(population)

    # Evaluasi fitness populasi
    def evaluate_population(population):
        fitnesses = []
        metrics_list = []
        for individual in population:
            rmse, mae, mape, fitness = objective(individual)
            fitnesses.append(fitness)
            metrics_list.append({"RMSE": rmse, "MAE": mae, "MAPE": mape})
        return np.array(fitnesses), metrics_list

    # Seleksi parent berdasarkan fitness tertinggi
    def select_parents(population, fitnesses, selection_rate):
        n_selected = int(len(population) * selection_rate)
        sorted_indices = np.argsort(fitnesses)[::-1]
        selected_indices = sorted_indices[:n_selected]
        return population[selected_indices], fitnesses[selected_indices]

    # Crossover arithmetic
    def crossover(parent1, parent2, bounds, crossover_rate):
        if random.random() < crossover_rate:
            alpha = random.random()
            child1 = alpha * parent1 + (1 - alpha) * parent2
            child2 = (1 - alpha) * parent1 + alpha * parent2
            for i in range(len(bounds)):
                child1[i] = np.clip(child1[i], bounds[i][0], bounds[i][1])
                child2[i] = np.clip(child2[i], bounds[i][0], bounds[i][1])
            return child1, child2
        else:
            return parent1.copy(), parent2.copy()

    # Mutasi adaptive Gaussian
    def mutate(individual, bounds, mutation_rate, generation, max_generations):
        mutated = individual.copy()
        adaptive_rate = mutation_rate * (1 - generation / max_generations) * 0.5 + mutation_rate * 0.5
        
        for i in range(len(bounds)):
            if random.random() < adaptive_rate:
                range_size = bounds[i][1] - bounds[i][0]
                mutation_strength = 0.1 * (1 - generation / max_generations) + 0.05 * (generation / max_generations)
                noise = np.random.normal(0, range_size * mutation_strength)
                mutated[i] = np.clip(mutated[i] + noise, bounds[i][0], bounds[i][1])
        return mutated

    # Inisialisasi populasi
    population = initialize_population(population_size, bounds, warm_start=warm_start_params)
    
    # Track best solution
    best_params = None
    best_metrics = {"RMSE": np.inf, "MAE": np.inf, "MAPE": np.inf}
    best_fitness = -np.inf
    history = {"rmse": [], "mae": [], "mape": []}
    log_generations = []

    print("\n=== Memulai Optimasi SVR dengan Genetic Algorithm ===")
    
    # Proses evolusi generasi
    for gen in range(n_generations):
        print(f"Generasi {gen+1}/{n_generations} ...")

        # Evaluasi populasi
        fitnesses, metrics_list = evaluate_population(population)

        # Update best solution
        best_gen_idx = np.argmax(fitnesses)
        if fitnesses[best_gen_idx] > best_fitness:
            best_fitness = fitnesses[best_gen_idx]
            best_params = population[best_gen_idx].copy()
            best_metrics = metrics_list[best_gen_idx].copy()

        # Seleksi parent
        parents, parent_fitnesses = select_parents(population, fitnesses, selection_rate)

        # Crossover & mutasi untuk generasi baru
        new_population = []
        
        # Elitism: simpan 10% individu terbaik
        n_elite = int(population_size * 0.1)
        elite_indices = np.argsort(fitnesses)[::-1][:n_elite]
        for idx in elite_indices:
            new_population.append(population[idx].copy())

        # Generate offspring
        while len(new_population) < population_size:
            # Pilih 2 parent secara random dari parent pool
            parent1_idx = random.randint(0, len(parents) - 1)
            parent2_idx = random.randint(0, len(parents) - 1)
            parent1 = parents[parent1_idx]
            parent2 = parents[parent2_idx]

            # Crossover
            child1, child2 = crossover(parent1, parent2, bounds, crossover_rate)

            # Mutasi
            child1 = mutate(child1, bounds, mutation_rate, gen, n_generations)
            child2 = mutate(child2, bounds, mutation_rate, gen, n_generations)

            new_population.append(child1)
            if len(new_population) < population_size:
                new_population.append(child2)

        population = np.array(new_population[:population_size])

        # Simpan history
        history["rmse"].append(best_metrics["RMSE"])
        history["mae"].append(best_metrics["MAE"])
        history["mape"].append(best_metrics["MAPE"])

        # Log generasi
        log_generations.append({
            "generasi": gen + 1,
            "C": float(best_params[0]),
            "epsilon": float(best_params[1]),
            "gamma": float(best_params[2]),
            "rmse": float(best_metrics["RMSE"]),
            "mae": float(best_metrics["MAE"]),
            "mape": float(best_metrics["MAPE"]),
            "population_size": population_size,
            "n_generations": n_generations
        })

        print(
            f"Best RMSE: {best_metrics['RMSE']:.4f}, "
            f"MAE: {best_metrics['MAE']:.4f}, "
            f"MAPE: {best_metrics['MAPE']:.2f}%"
        )

    print("\n=== Optimasi GA Selesai ===")
    print(f"Best Parameters: C={best_params[0]:.4f}, epsilon={best_params[1]:.4f}, gamma={best_params[2]:.4f}")
    print(
        f"Best RMSE: {best_metrics['RMSE']:.4f}, "
        f"MAE: {best_metrics['MAE']:.4f}, "
        f"MAPE: {best_metrics['MAPE']:.2f}%"
    )
    
    # Local search: fine-tuning di sekitar solusi terbaik
    print("\n=== Memulai Local Search (Fine-tuning) ===")
    best_params_refined = best_params.copy()
    best_metrics_refined = best_metrics.copy()
    best_fitness_refined = best_fitness
    
    search_range_ratio = 0.05
    n_local_steps = 10
    
    for param_idx in range(len(bounds)):
        param_range = bounds[param_idx][1] - bounds[param_idx][0]
        step_size = param_range * search_range_ratio / n_local_steps
        
        # Cari arah yang lebih baik
        current_best = best_params_refined[param_idx]
        test_params = best_params_refined.copy()
        
        # Test naik dan turun
        for direction in [-1, 1]:
            for step in range(1, n_local_steps + 1):
                test_value = current_best + direction * step * step_size
                test_value = np.clip(test_value, bounds[param_idx][0], bounds[param_idx][1])
                test_params[param_idx] = test_value
                
                rmse, mae, mape, fitness = objective(test_params)
                
                if fitness > best_fitness_refined:
                    best_fitness_refined = fitness
                    best_params_refined = test_params.copy()
                    best_metrics_refined = {"RMSE": rmse, "MAE": mae, "MAPE": mape}
                    print(f"Local search improvement! RMSE: {rmse:.4f}, MAE: {mae:.4f}, MAPE: {mape:.2f}%")
                else:
                    break
        
        best_params_refined[param_idx] = np.clip(best_params_refined[param_idx], 
                                                  bounds[param_idx][0], bounds[param_idx][1])
    
    # Gunakan hasil refined jika lebih baik
    if best_metrics_refined["RMSE"] < best_metrics["RMSE"]:
        print(f"\nLocal search berhasil meningkatkan RMSE: {best_metrics['RMSE']:.4f} -> {best_metrics_refined['RMSE']:.4f}")
        best_params = best_params_refined
        best_metrics = best_metrics_refined
        best_fitness = best_fitness_refined
    else:
        print("\nLocal search tidak menemukan improvement yang signifikan")
    
    print(f"\nFinal Best Parameters: C={best_params[0]:.4f}, epsilon={best_params[1]:.4f}, gamma={best_params[2]:.4f}")
    print(
        f"Final Best RMSE: {best_metrics['RMSE']:.4f}, "
        f"MAE: {best_metrics['MAE']:.4f}, "
        f"MAPE: {best_metrics['MAPE']:.2f}%"
    )

    return best_params, best_metrics, history, log_generations

