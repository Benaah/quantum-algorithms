#!/usr/bin/env python3
"""
Grover's Search Algorithm Implementation
Searches for marked items in an unstructured database with quadratic speedup.
"""

import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, Aer, execute
from qiskit.visualization import plot_histogram
from math import pi, sqrt, floor


class GroversSearch:
    """
    Implementation of Grover's Search Algorithm for finding marked items
    in an unstructured database with O(√N) queries instead of O(N).
    """
    
    def __init__(self, num_qubits, marked_items):
        """
        Initialize Grover's search with specified qubits and marked items.
        
        Args:
            num_qubits (int): Number of qubits to use
            marked_items (list): List of marked items to search for
        """
        self.num_qubits = num_qubits
        self.num_states = 2 ** num_qubits
        self.marked_items = marked_items
        
        # Calculate optimal number of iterations
        self.optimal_iterations = floor(pi / 4 * sqrt(self.num_states / len(marked_items)))
        
        print(f"Initialized Grover's Search with {num_qubits} qubits")
        print(f"Searching for marked items: {marked_items}")
        print(f"Optimal iterations: {self.optimal_iterations}")
    
    def create_oracle(self):
        """
        Create the oracle circuit that marks the target states.
        """
        oracle = QuantumCircuit(self.num_qubits, name="Oracle")
        
        # Create oracle that flips the phase of marked items
        for item in self.marked_items:
            # Convert item to binary representation
            binary = format(item, f'0{self.num_qubits}b')
            
            # Apply X gates to qubits that should be 0
            for i, bit in enumerate(binary):
                if bit == '0':
                    oracle.x(i)
            
            # Apply multi-controlled Z gate
            oracle.h(self.num_qubits - 1)
            oracle.mct(list(range(self.num_qubits - 1)), self.num_qubits - 1)
            oracle.h(self.num_qubits - 1)
            
            # Apply X gates again to return to original state
            for i, bit in enumerate(binary):
                if bit == '0':
                    oracle.x(i)
        
        return oracle
    
    def create_diffusion_operator(self):
        """
        Create the diffusion operator (inversion about the mean).
        """
        diffusion = QuantumCircuit(self.num_qubits, name="Diffusion")
        
        # Apply H gates to all qubits
        diffusion.h(range(self.num_qubits))
        
        # Apply X gates to all qubits
        diffusion.x(range(self.num_qubits))
        
        # Apply multi-controlled Z gate
        diffusion.h(self.num_qubits - 1)
        diffusion.mct(list(range(self.num_qubits - 1)), self.num_qubits - 1)
        diffusion.h(self.num_qubits - 1)
        
        # Apply X gates again
        diffusion.x(range(self.num_qubits))
        
        # Apply H gates again
        diffusion.h(range(self.num_qubits))
        
        return diffusion
    
    def create_grover_circuit(self, iterations=None):
        """
        Create the complete Grover's search circuit.
        
        Args:
            iterations (int): Number of Grover iterations. If None, uses optimal iterations.
            
        Returns:
            QuantumCircuit: Complete Grover's search circuit
        """
        if iterations is None:
            iterations = self.optimal_iterations
        
        # Create quantum circuit
        circuit = QuantumCircuit(self.num_qubits, self.num_qubits)
        
        # Initialize superposition
        circuit.h(range(self.num_qubits))
        
        # Create oracle and diffusion operator
        oracle = self.create_oracle()
        diffusion = self.create_diffusion_operator()
        
        # Apply Grover iterations
        for _ in range(iterations):
            circuit.append(oracle, range(self.num_qubits))
            circuit.append(diffusion, range(self.num_qubits))
        
        # Measure all qubits
        circuit.measure(range(self.num_qubits), range(self.num_qubits))
        
        return circuit
    
    def run_search(self, shots=1024, iterations=None):
        """
        Run Grover's search algorithm.
        
        Args:
            shots (int): Number of shots to run
            iterations (int): Number of iterations (optional)
            
        Returns:
            dict: Measurement results
        """
        # Create circuit
        circuit = self.create_grover_circuit(iterations)
        
        # Run simulation
        backend = Aer.get_backend('qasm_simulator')
        job = execute(circuit, backend, shots=shots)
        result = job.result()
        counts = result.get_counts()
        
        return counts
    
    def analyze_results(self, counts):
        """
        Analyze the results of Grover's search.
        
        Args:
            counts (dict): Measurement results
            
        Returns:
            dict: Analysis results
        """
        # Convert binary results to decimal
        decimal_counts = {}
        for binary, count in counts.items():
            decimal = int(binary, 2)
            decimal_counts[decimal] = decimal_counts.get(decimal, 0) + count
        
        # Find most probable states
        sorted_results = sorted(decimal_counts.items(), key=lambda x: x[1], reverse=True)
        
        print("\nGrover's Search Results:")
        print("=" * 40)
        print(f"Top 5 most probable states:")
        for i, (state, count) in enumerate(sorted_results[:5]):
            probability = count / sum(decimal_counts.values()) * 100
            marked = "✓ MARKED" if state in self.marked_items else ""
            print(f"{i+1}. State {state}: {count} counts ({probability:.1f}%){marked}")
        
        # Calculate success probability
        success_count = sum(decimal_counts.get(item, 0) for item in self.marked_items)
        success_prob = success_count / sum(decimal_counts.values()) * 100
        
        print(f"\nSuccess probability: {success_prob:.1f}%")
        print(f"Theoretical maximum: {sin(pi/4 * sqrt(self.num_states/len(self.marked_items)))**2 * 100:.1f}%")
        
        return {
            'success_probability': success_prob,
            'sorted_results': sorted_results,
            'decimal_counts': decimal_counts
        }
    
    def visualize_results(self, counts, save_path=None):
        """
        Visualize the results of Grover's search.
        
        Args:
            counts (dict): Measurement results
            save_path (str): Path to save the plot
        """
        plt.figure(figsize=(12, 6))
        
        # Convert to decimal for better visualization
        decimal_counts = {}
        for binary, count in counts.items():
            decimal = int(binary, 2)
            decimal_counts[decimal] = decimal_counts.get(decimal, 0) + count
        
        # Create bar plot
        states = list(range(self.num_states))
        counts_list = [decimal_counts.get(state, 0) for state in states]
        
        colors = ['red' if state in self.marked_items else 'blue' for state in states]
        
        plt.bar(states, counts_list, color=colors, alpha=0.7)
        plt.xlabel('Quantum State')
        plt.ylabel('Measurement Counts')
        plt.title('Grover\'s Search Results')
        plt.xticks(states)
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='red', alpha=0.7, label='Marked Items'),
                          Patch(facecolor='blue', alpha=0.7, label='Unmarked Items')]
        plt.legend(handles=legend_elements)
        
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
        plt.show()


def demonstrate_grovers_search():
    """
    Demonstrate Grover's search algorithm with different examples.
    """
    print("Grover's Search Algorithm Demonstration")
    print("=" * 50)
    
    # Example 1: Search for single item in 4-qubit system
    print("\nExample 1: Single item search (4 qubits)")
    print("-" * 40)
    
    grover1 = GroversSearch(num_qubits=4, marked_items=[5])
    counts1 = grover1.run_search(shots=2048)
    analysis1 = grover1.analyze_results(counts1)
    grover1.visualize_results(counts1, save_path="grovers_search_single.png")
    
    # Example 2: Search for multiple items in 3-qubit system
    print("\nExample 2: Multiple items search (3 qubits)")
    print("-" * 40)
    
    grover2 = GroversSearch(num_qubits=3, marked_items=[2, 5])
    counts2 = grover2.run_search(shots=2048)
    analysis2 = grover2.analyze_results(counts2)
    grover2.visualize_results(counts2, save_path="grovers_search_multiple.png")
    
    # Example 3: Compare different iteration counts
    print("\nExample 3: Effect of iteration count")
    print("-" * 40)
    
    grover3 = GroversSearch(num_qubits=3, marked_items=[4])
    
    iterations_to_test = [1, 2, 3, 4, 5]
    success_probs = []
    
    for iterations in iterations_to_test:
        counts = grover3.run_search(shots=1024, iterations=iterations)
        analysis = grover3.analyze_results(counts)
        success_probs.append(analysis['success_probability'])
    
    # Plot iteration vs success probability
    plt.figure(figsize=(10, 6))
    plt.plot(iterations_to_test, success_probs, 'bo-', linewidth=2, markersize=8)
    plt.axhline(y=100, color='r', linestyle='--', alpha=0.7, label='Theoretical Maximum')
    plt.xlabel('Number of Iterations')
    plt.ylabel('Success Probability (%)')
    plt.title('Grover\'s Search: Iterations vs Success Probability')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("grovers_iterations_analysis.png")
    plt.show()
    
    print(f"\nOptimal iterations for 3-qubit system: {grover3.optimal_iterations}")
    print("Success probabilities for different iteration counts:")
    for i, (iterations, prob) in enumerate(zip(iterations_to_test, success_probs)):
        print(f"  {iterations} iterations: {prob:.1f}%")


if __name__ == "__main__":
    demonstrate_grovers_search()