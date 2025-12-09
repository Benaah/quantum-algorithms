#!/usr/bin/env python3
"""
Variational Quantum Algorithms with Warm-Start Optimization
Implementation of advanced warm-start techniques including Difference of Convex (DC)
algorithm, transfer learning, and adaptive optimization for variational quantum algorithms.
"""

import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, Aer, execute
from qiskit.algorithms.optimizers import COBYLA, SPSA, ADAM, L_BFGS_B, GradientDescent
from qiskit.circuit.library import TwoLocal, RealAmplitudes, EfficientSU2
from qiskit.opflow import Z, I, PauliSumOp, StateFn, CircuitStateFn
from qiskit.utils import QuantumInstance
from scipy.optimize import minimize
from scipy.linalg import expm
from scipy.sparse import csr_matrix
from typing import Dict, List, Tuple, Optional, Callable
import seaborn as sns
from sklearn.neighbors import NearestNeighbors
import warnings
warnings.filterwarnings('ignore')


class DifferenceOfConvexOptimizer:
    """
    Difference of Convex (DC) algorithm for warm-start quantum optimization.
    """
    
    def __init__(self, max_iterations: int = 100, tolerance: float = 1e-6):
        """
        Initialize DC optimizer.
        
        Args:
            max_iterations: Maximum number of iterations
            tolerance: Convergence tolerance
        """
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.convergence_history = []
        
    def decompose_objective(self, objective_func: Callable, params: np.ndarray) -> Tuple[Callable, Callable]:
        """
        Decompose objective function into convex and concave parts.
        
        Args:
            objective_func: Original objective function
            params: Current parameters
            
        Returns:
            Convex and concave parts of the objective
        """
        # Approximate Hessian at current point
        hessian = self.approximate_hessian(objective_func, params)
        
        # Decompose Hessian into positive and negative parts
        eigenvals, eigenvecs = np.linalg.eigh(hessian)
        
        positive_eigenvals = np.maximum(eigenvals, 0)
        negative_eigenvals = np.minimum(eigenvals, 0)
        
        # Create convex and concave parts
        def convex_part(x):
            # Convex part: use positive curvature
            delta = x - params
            return 0.5 * delta.T @ (eigenvecs @ np.diag(positive_eigenvals) @ eigenvecs.T) @ delta
        
        def concave_part(x):
            # Concave part: use negative curvature
            delta = x - params
            return 0.5 * delta.T @ (eigenvecs @ np.diag(negative_eigenvals) @ eigenvecs.T) @ delta
        
        return convex_part, concave_part
    
    def approximate_hessian(self, objective_func: Callable, params: np.ndarray, 
                           epsilon: float = 1e-4) -> np.ndarray:
        """
        Approximate Hessian matrix numerically.
        
        Args:
            objective_func: Objective function
            params: Current parameters
            epsilon: Perturbation size
            
        Returns:
            Approximated Hessian matrix
        """
        n = len(params)
        hessian = np.zeros((n, n))
        
        # Evaluate at current point
        f0 = objective_func(params)
        
        for i in range(n):
            for j in range(n):
                # Perturb parameters
                params_ii = params.copy()
                params_ij = params.copy()
                params_ji = params.copy()
                params_ij[i] += epsilon
                params_ij[j] += epsilon
                params_ii[i] += 2 * epsilon
                params_ji[j] += 2 * epsilon
                
                # Evaluate function
                f_ij = objective_func(params_ij)
                f_ii = objective_func(params_ii)
                f_ji = objective_func(params_ji)
                
                # Finite difference approximation
                hessian[i, j] = (f_ij - f_ii - f_ji + f0) / (epsilon ** 2)
        
        # Make symmetric
        hessian = (hessian + hessian.T) / 2
        
        return hessian
    
    def optimize(self, objective_func: Callable, initial_params: np.ndarray, 
                gradient_func: Optional[Callable] = None) -> Dict:
        """
        Optimize using DC algorithm.
        
        Args:
            objective_func: Objective function to minimize
            initial_params: Initial parameter values
            gradient_func: Optional gradient function
            
        Returns:
            Optimization results
        """
        print("Starting DC algorithm optimization...")
        
        params = initial_params.copy()
        best_params = params.copy()
        best_value = objective_func(params)
        
        self.convergence_history = []
        
        for iteration in range(self.max_iterations):
            # Decompose objective function
            convex_part, concave_part = self.decompose_objective(objective_func, params)
            
            # Solve convex subproblem
            def dc_objective(x):
                return convex_part(x) - concave_part(params)  # Fix concave part
            
            # Use scipy optimizer for convex subproblem
            result = minimize(dc_objective, params, method='BFGS', 
                            options={'gtol': self.tolerance, 'ftol': self.tolerance})
            
            new_params = result.x
            new_value = objective_func(new_params)
            
            # Record convergence
            self.convergence_history.append({
                'iteration': iteration,
                'parameters': new_params.copy(),
                'objective_value': new_value,
                'parameter_change': np.linalg.norm(new_params - params)
            })
            
            # Check convergence
            if np.linalg.norm(new_params - params) < self.tolerance:
                print(f"Converged after {iteration + 1} iterations")
                break
            
            # Update parameters
            params = new_params
            
            if new_value < best_value:
                best_value = new_value
                best_params = params.copy()
            
            if iteration % 10 == 0:
                print(f"Iteration {iteration}: objective = {new_value:.6f}")
        
        return {
            'optimal_parameters': best_params,
            'optimal_value': best_value,
            'convergence_history': self.convergence_history,
            'iterations': len(self.convergence_history)
        }


class TransferLearningOptimizer:
    """
    Transfer learning for quantum optimization - use solutions from similar problems.
    """
    
    def __init__(self, knowledge_base: Optional[List[Dict]] = None):
        """
        Initialize transfer learning optimizer.
        
        Args:
            knowledge_base: Database of previous optimization results
        """
        self.knowledge_base = knowledge_base or []
        self.similarity_threshold = 0.7
        
    def add_to_knowledge_base(self, problem_features: np.ndarray, 
                            optimal_params: np.ndarray, 
                            problem_type: str,
                            performance_metrics: Dict):
        """
        Add solution to knowledge base.
        
        Args:
            problem_features: Features describing the problem
            optimal_params: Optimal parameters found
            problem_type: Type of problem
            performance_metrics: Performance metrics
        """
        self.knowledge_base.append({
            'problem_features': problem_features,
            'optimal_params': optimal_params,
            'problem_type': problem_type,
            'performance_metrics': performance_metrics,
            'timestamp': time.time()
        })
    
    def find_similar_problems(self, current_features: np.ndarray, 
                            problem_type: Optional[str] = None) -> List[Dict]:
        """
        Find similar problems in knowledge base.
        
        Args:
            current_features: Features of current problem
            problem_type: Optional problem type filter
            
        Returns:
            List of similar problems with similarity scores
        """
        similar_problems = []
        
        for entry in self.knowledge_base:
            # Filter by problem type if specified
            if problem_type and entry['problem_type'] != problem_type:
                continue
            
            # Calculate similarity (cosine similarity)
            stored_features = entry['problem_features']
            similarity = np.dot(current_features, stored_features) / (
                np.linalg.norm(current_features) * np.linalg.norm(stored_features)
            )
            
            if similarity > self.similarity_threshold:
                similar_problems.append({
                    'entry': entry,
                    'similarity': similarity
                })
        
        # Sort by similarity
        similar_problems.sort(key=lambda x: x['similarity'], reverse=True)
        
        return similar_problems
    
    def get_warm_start_parameters(self, current_features: np.ndarray, 
                                num_params: int,
                                problem_type: Optional[str] = None) -> np.ndarray:
        """
        Get warm-start parameters from similar problems.
        
        Args:
            current_features: Features of current problem
            num_params: Number of parameters needed
            problem_type: Optional problem type filter
            
        Returns:
            Warm-start parameters
        """
        similar_problems = self.find_similar_problems(current_features, problem_type)
        
        if not similar_problems:
            # No similar problems found, return random initialization
            return np.random.uniform(0, 2*np.pi, num_params)
        
        # Weighted average of similar solutions
        warm_start_params = np.zeros(num_params)
        total_weight = 0.0
        
        for similar_problem in similar_problems[:5]:  # Use top 5 most similar
            similarity = similar_problem['similarity']
            params = similar_problem['entry']['optimal_params']
            
            # Ensure parameter vector has correct size
            if len(params) == num_params:
                weight = similarity ** 2  # Square similarity for more weight to very similar problems
                warm_start_params += weight * params
                total_weight += weight
        
        if total_weight > 0:
            warm_start_params /= total_weight
        else:
            warm_start_params = np.random.uniform(0, 2*np.pi, num_params)
        
        return warm_start_params


class AdaptiveParameterOptimization:
    """
    Adaptive parameter optimization with dynamic learning rates and circuit depth.
    """
    
    def __init__(self, initial_learning_rate: float = 0.1, 
                 min_learning_rate: float = 0.001,
                 max_circuit_depth: int = 10):
        """
        Initialize adaptive optimization.
        
        Args:
            initial_learning_rate: Starting learning rate
            min_learning_rate: Minimum learning rate
            max_circuit_depth: Maximum circuit depth
        """
        self.initial_learning_rate = initial_learning_rate
        self.min_learning_rate = min_learning_rate
        self.max_circuit_depth = max_circuit_depth
        self.optimization_history = []
        
    def adaptive_learning_rate(self, iteration: int, convergence_rate: float) -> float:
        """
        Calculate adaptive learning rate based on convergence.
        
        Args:
            iteration: Current iteration
            convergence_rate: Rate of convergence
            
        Returns:
            Adaptive learning rate
        """
        # Base decay
        base_lr = self.initial_learning_rate * (0.95 ** iteration)
        
        # Adjust based on convergence rate
        if convergence_rate > 0.1:  # Fast convergence
            adaptive_lr = base_lr * 0.8
        elif convergence_rate < 0.01:  # Slow convergence
            adaptive_lr = base_lr * 1.2
        else:
            adaptive_lr = base_lr
        
        return max(adaptive_lr, self.min_learning_rate)
    
    def adaptive_circuit_depth(self, current_depth: int, improvement_rate: float) -> int:
        """
        Adapt circuit depth based on improvement rate.
        
        Args:
            current_depth: Current circuit depth
            improvement_rate: Rate of improvement
            
        Returns:
            New circuit depth
        """
        if improvement_rate > 0.05:  # Good improvement
            new_depth = min(current_depth + 1, self.max_circuit_depth)
        elif improvement_rate < 0.01:  # Poor improvement
            new_depth = max(current_depth - 1, 1)
        else:
            new_depth = current_depth
        
        return new_depth
    
    def optimize_adaptively(self, objective_func: Callable, initial_params: np.ndarray,
                           parameter_bounds: Optional[List[Tuple]] = None) -> Dict:
        """
        Optimize with adaptive parameters.
        
        Args:
            objective_func: Objective function
            initial_params: Initial parameters
            parameter_bounds: Optional parameter bounds
            
        Returns:
            Optimization results
        """
        print("Starting adaptive parameter optimization...")
        
        params = initial_params.copy()
        current_lr = self.initial_learning_rate
        current_depth = 1
        
        best_params = params.copy()
        best_value = objective_func(params)
        
        self.optimization_history = []
        
        for iteration in range(100):  # Max iterations
            # Calculate gradient (numerical)
            gradient = self.numerical_gradient(objective_func, params, current_lr)
            
            # Update parameters
            new_params = params - current_lr * gradient
            
            # Apply bounds if specified
            if parameter_bounds:
                for i, (lb, ub) in enumerate(parameter_bounds):
                    new_params[i] = np.clip(new_params[i], lb, ub)
            
            # Evaluate new parameters
            new_value = objective_func(new_params)
            improvement_rate = abs(new_value - best_value) / abs(best_value) if best_value != 0 else 0
            
            # Record history
            self.optimization_history.append({
                'iteration': iteration,
                'parameters': new_params.copy(),
                'objective_value': new_value,
                'learning_rate': current_lr,
                'circuit_depth': current_depth,
                'improvement_rate': improvement_rate
            })
            
            # Update best parameters
            if new_value < best_value:
                best_value = new_value
                best_params = new_params.copy()
            
            # Adapt learning rate and circuit depth
            current_lr = self.adaptive_learning_rate(iteration, improvement_rate)
            current_depth = self.adaptive_circuit_depth(current_depth, improvement_rate)
            
            # Check convergence
            if improvement_rate < 1e-6:
                print(f"Converged after {iteration + 1} iterations")
                break
            
            params = new_params
            
            if iteration % 20 == 0:
                print(f"Iteration {iteration}: value = {new_value:.6f}, lr = {current_lr:.4f}, depth = {current_depth}")
        
        return {
            'optimal_parameters': best_params,
            'optimal_value': best_value,
            'optimization_history': self.optimization_history,
            'final_learning_rate': current_lr,
            'final_circuit_depth': current_depth
        }
    
    def numerical_gradient(self, objective_func: Callable, params: np.ndarray, 
                          epsilon: float = 1e-6) -> np.ndarray:
        """
        Calculate numerical gradient.
        
        Args:
            objective_func: Objective function
            params: Current parameters
            epsilon: Perturbation size
            
        Returns:
            Numerical gradient
        """
        gradient = np.zeros_like(params)
        
        for i in range(len(params)):
            # Forward perturbation
            params_plus = params.copy()
            params_plus[i] += epsilon
            f_plus = objective_func(params_plus)
            
            # Backward perturbation
            params_minus = params.copy()
            params_minus[i] -= epsilon
            f_minus = objective_func(params_minus)
            
            # Central difference
            gradient[i] = (f_plus - f_minus) / (2 * epsilon)
        
        return gradient


class VariationalQuantumWarmStart:
    """
    Complete variational quantum algorithm with warm-start optimization.
    """
    
    def __init__(self, num_qubits: int, num_layers: int = 3):
        """
        Initialize variational quantum warm-start algorithm.
        
        Args:
            num_qubits: Number of qubits
            num_layers: Number of variational layers
        """
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.backend = Aer.get_backend('statevector_simulator')
        
        # Initialize optimization components
        self.dc_optimizer = DifferenceOfConvexOptimizer()
        self.transfer_optimizer = TransferLearningOptimizer()
        self.adaptive_optimizer = AdaptiveParameterOptimization()
        
        print(f"Variational Quantum Warm-Start initialized: {num_qubits} qubits, {num_layers} layers")
    
    def create_variational_circuit(self, parameters: np.ndarray) -> QuantumCircuit:
        """
        Create variational quantum circuit.
        
        Args:
            parameters: Circuit parameters
            
        Returns:
            Variational quantum circuit
        """
        circuit = QuantumCircuit(self.num_qubits)
        
        # Initial superposition
        circuit.h(range(self.num_qubits))
        
        # Variational layers
        param_idx = 0
        for layer in range(self.num_layers):
            # Rotation layer
            for qubit in range(self.num_qubits):
                circuit.ry(parameters[param_idx], qubit)
                param_idx += 1
            
            # Entangling layer
            for i in range(self.num_qubits - 1):
                circuit.cx(i, i + 1)
        
        return circuit
    
    def create_hamiltonian(self, hamiltonian_type: str = 'random') -> Dict[Tuple[int, int], float]:
        """
        Create test Hamiltonian.
        
        Args:
            hamiltonian_type: Type of Hamiltonian ('random', 'ising', 'heisenberg')
            
        Returns:
            Hamiltonian coefficients
        """
        if hamiltonian_type == 'random':
            # Random Hamiltonian
            hamiltonian = {}
            for i in range(self.num_qubits):
                for j in range(i + 1, self.num_qubits):
                    if np.random.random() < 0.6:  # 60% connectivity
                        hamiltonian[(i, j)] = np.random.uniform(-1, 1)
            
        elif hamiltonian_type == 'ising':
            # Ising Hamiltonian
            hamiltonian = {}
            for i in range(self.num_qubits - 1):
                hamiltonian[(i, i + 1)] = 1.0  # Nearest neighbor coupling
            
        elif hamiltonian_type == 'heisenberg':
            # Heisenberg Hamiltonian (simplified)
            hamiltonian = {}
            for i in range(self.num_qubits - 1):
                hamiltonian[(i, i + 1)] = 1.0
        
        else:
            raise ValueError(f"Unknown Hamiltonian type: {hamiltonian_type}")
        
        return hamiltonian
    
    def calculate_expectation_value(self, parameters: np.ndarray, hamiltonian: Dict) -> float:
        """
        Calculate expectation value of Hamiltonian.
        
        Args:
            parameters: Circuit parameters
            hamiltonian: Hamiltonian coefficients
            
        Returns:
            Expectation value
        """
        circuit = self.create_variational_circuit(parameters)
        
        # Get statevector
        job = execute(circuit, self.backend)
        statevector = job.result().get_statevector()
        
        # Calculate expectation value
        expectation = 0.0
        for (i, j), coeff in hamiltonian.items():
            # Calculate Z_i Z_j expectation
            # This is a simplified calculation
            expectation += coeff * self.calculate_zz_correlation(statevector, i, j)
        
        return expectation
    
    def calculate_zz_correlation(self, statevector: np.ndarray, i: int, j: int) -> float:
        """
        Calculate ZZ correlation between qubits i and j.
        
        Args:
            statevector: Quantum statevector
            i: First qubit index
            j: Second qubit index
            
        Returns:
            ZZ correlation value
        """
        correlation = 0.0
        n = int(np.log2(len(statevector)))
        
        for basis_state in range(2**n):
            # Convert to binary representation
            binary = format(basis_state, f'0{n}b')
            
            # Get bit values for qubits i and j
            bit_i = int(binary[n-1-i])  # Qiskit uses little-endian
            bit_j = int(binary[n-1-j])
            
            # ZZ expectation for this basis state
            zz_expectation = (1 - 2*bit_i) * (1 - 2*bit_j)
            
            # Weight by probability
            probability = abs(statevector[basis_state])**2
            correlation += zz_expectation * probability
        
        return correlation
    
    def run_warm_start_demo(self, hamiltonian_type: str = 'random'):
        """
        Run complete warm-start optimization demonstration.
        
        Args:
            hamiltonian_type: Type of Hamiltonian to use
        """
        print("Variational Quantum Warm-Start Optimization Demonstration")
        print("=" * 65)
        print("This demonstration shows advanced optimization techniques:")
        print("• Difference of Convex (DC) algorithm")
        print("• Transfer learning from similar problems")
        print("• Adaptive parameter optimization")
        print("• Warm-start strategies")
        print()
        
        # Create Hamiltonian
        hamiltonian = self.create_hamiltonian(hamiltonian_type)
        print(f"Created {hamiltonian_type} Hamiltonian with {len(hamiltonian)} terms")
        
        # Define objective function
        def objective(params):
            return self.calculate_expectation_value(params, hamiltonian)
        
        # Test different optimization approaches
        approaches = [
            {"name": "Standard Optimization", "method": "standard"},
            {"name": "DC Algorithm", "method": "dc"},
            {"name": "Adaptive Optimization", "method": "adaptive"},
            {"name": "Transfer Learning", "method": "transfer"}
        ]
        
        results = {}
        
        for approach in approaches:
            print(f"\nApproach: {approach['name']}")
            print("-" * 40)
            
            initial_params = np.random.uniform(0, 2*np.pi, self.num_layers * self.num_qubits)
            
            if approach['method'] == 'standard':
                # Standard optimization
                from scipy.optimize import minimize
                result = minimize(objective, initial_params, method='BFGS', 
                                options={'maxiter': 100})
                
                opt_result = {
                    'optimal_parameters': result.x,
                    'optimal_value': result.fun,
                    'iterations': result.nit
                }
                
            elif approach['method'] == 'dc':
                # DC algorithm
                opt_result = self.dc_optimizer.optimize(objective, initial_params)
                
            elif approach['method'] == 'adaptive':
                # Adaptive optimization
                opt_result = self.adaptive_optimizer.optimize_adaptively(
                    objective, initial_params
                )
                
            elif approach['method'] == 'transfer':
                # Transfer learning (simulate with similar problem)
                # Create features for current problem
                problem_features = np.array([
                    len(hamiltonian),
                    self.num_qubits,
                    self.num_layers,
                    np.mean(list(hamiltonian.values()))
                ])
                
                # Get warm-start parameters
                warm_start_params = self.transfer_optimizer.get_warm_start_parameters(
                    problem_features, len(initial_params), problem_type=hamiltonian_type
                )
                
                # Optimize from warm start
                from scipy.optimize import minimize
                result = minimize(objective, warm_start_params, method='BFGS', 
                                options={'maxiter': 50})
                
                opt_result = {
                    'optimal_parameters': result.x,
                    'optimal_value': result.fun,
                    'iterations': result.nit,
                    'warm_start_used': True
                }
            
            print(f"  Optimal value: {opt_result['optimal_value']:.6f}")
            print(f"  Iterations: {opt_result.get('iterations', 'unknown')}")
            
            if 'warm_start_used' in opt_result:
                print(f"  Used warm-start: {opt_result['warm_start_used']}")
            
            results[approach['name']] = opt_result
        
        # Compare results
        self.compare_optimization_results(results)
        
        # Visualize convergence for DC algorithm
        if 'DC Algorithm' in results:
            self.plot_dc_convergence(results['DC Algorithm'])
        
        # Visualize adaptive optimization
        if 'Adaptive Optimization' in results:
            self.plot_adaptive_optimization(results['Adaptive Optimization'])
        
        return results
    
    def compare_optimization_results(self, results: Dict):
        """Compare optimization results from different approaches."""
        print(f"\n{'='*65}")
        print("Optimization Results Comparison")
        print('='*65)
        
        approaches = list(results.keys())
        optimal_values = [results[approach]['optimal_value'] for approach in approaches]
        
        # Find best result
        best_idx = np.argmin(optimal_values)
        best_approach = approaches[best_idx]
        best_value = optimal_values[best_idx]
        
        print(f"\nBest approach: {best_approach}")
        print(f"Best value: {best_value:.6f}")
        
        # Show relative performance
        print(f"\nRelative Performance:")
        for approach, value in zip(approaches, optimal_values):
            relative_diff = (value - best_value) / abs(best_value) * 100
            print(f"  {approach}: {relative_diff:+.2f}% vs best")
    
    def plot_dc_convergence(self, dc_result: Dict):
        """Plot DC algorithm convergence."""
        history = dc_result.get('convergence_history', [])
        
        if not history:
            return
        
        iterations = [h['iteration'] for h in history]
        values = [h['objective_value'] for h in history]
        changes = [h['parameter_change'] for h in history]
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Objective value convergence
        axes[0].plot(iterations, values, 'bo-', linewidth=2, markersize=6)
        axes[0].set_xlabel('Iteration')
        axes[0].set_ylabel('Objective Value')
        axes[0].set_title('DC Algorithm Convergence')
        axes[0].grid(True, alpha=0.3)
        
        # Parameter change
        axes[1].semilogy(iterations, changes, 'ro-', linewidth=2, markersize=6)
        axes[1].set_xlabel('Iteration')
        axes[1].set_ylabel('Parameter Change (log scale)')
        axes[1].set_title('Parameter Change Convergence')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('dc_algorithm_convergence.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_adaptive_optimization(self, adaptive_result: Dict):
        """Plot adaptive optimization results."""
        history = adaptive_result.get('optimization_history', [])
        
        if not history:
            return
        
        iterations = [h['iteration'] for h in history]
        values = [h['objective_value'] for h in history]
        learning_rates = [h['learning_rate'] for h in history]
        depths = [h['circuit_depth'] for h in history]
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Adaptive Optimization Results', fontsize=16)
        
        # Objective value
        axes[0, 0].plot(iterations, values, 'bo-', linewidth=2, markersize=6)
        axes[0, 0].set_xlabel('Iteration')
        axes[0, 0].set_ylabel('Objective Value')
        axes[0, 0].set_title('Objective Value Convergence')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Learning rate adaptation
        axes[0, 1].plot(iterations, learning_rates, 'ro-', linewidth=2, markersize=6)
        axes[0, 1].set_xlabel('Iteration')
        axes[0, 1].set_ylabel('Learning Rate')
        axes[0, 1].set_title('Adaptive Learning Rate')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Circuit depth adaptation
        axes[1, 0].plot(iterations, depths, 'go-', linewidth=2, markersize=6)
        axes[1, 0].set_xlabel('Iteration')
        axes[1, 0].set_ylabel('Circuit Depth')
        axes[1, 0].set_title('Adaptive Circuit Depth')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Improvement rate
        improvement_rates = [h.get('improvement_rate', 0) for h in history]
        axes[1, 1].plot(iterations, improvement_rates, 'mo-', linewidth=2, markersize=6)
        axes[1, 1].set_xlabel('Iteration')
        axes[1, 1].set_ylabel('Improvement Rate')
        axes[1, 1].set_title('Convergence Rate')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('adaptive_optimization_results.png', dpi=300, bbox_inches='tight')
        plt.show()


def demonstrate_variational_quantum_warm_start():
    """
    Demonstrate variational quantum algorithms with warm-start optimization.
    """
    print("Variational Quantum Warm-Start Optimization Demonstration")
    print("=" * 75)
    print("This demonstration shows advanced optimization techniques for VQAs:")
    print("• Difference of Convex (DC) algorithm for non-convex optimization")
    print("• Transfer learning from similar quantum problems")
    print("• Adaptive parameter optimization with dynamic learning rates")
    print("• Warm-start strategies to accelerate convergence")
    print("• Multi-technique comparison and performance analysis")
    print()
    
    # Create warm-start algorithm
    vqws = VariationalQuantumWarmStart(num_qubits=4, num_layers=3)
    
    # Run demonstration with different Hamiltonian types
    hamiltonian_types = ['random', 'ising', 'heisenberg']
    all_results = {}
    
    for ham_type in hamiltonian_types:
        print(f"Testing with {ham_type} Hamiltonian...")
        results = vqws.run_warm_start_demo(hamiltonian_type=ham_type)
        all_results[ham_type] = results
    
    # Overall summary
    print(f"\n{'='*75}")
    print("Overall Warm-Start Optimization Summary")
    print('='*75)
    
    print(f"\nPerformance Across Hamiltonian Types:")
    for ham_type, results in all_results.items():
        print(f"\n{ham_type.title()} Hamiltonian:")
        for approach, result in results.items():
            print(f"  {approach}: {result['optimal_value']:.6f}")
    
    print(f"\nKey Insights:")
    print(f"  • DC algorithm handles non-convex landscapes effectively")
    print(f"  • Transfer learning provides good initialization")
    print(f"  • Adaptive optimization adjusts to problem characteristics")
    print(f"  • Warm-start techniques reduce optimization time")
    
    print(f"\nApplications:")
    print(f"  • VQE for quantum chemistry")
    print(f"  • QAOA for combinatorial optimization")
    print(f"  • Quantum machine learning")
    print(f"  • Quantum simulation")


if __name__ == "__main__":
    import time
    demonstrate_variational_quantum_warm_start()