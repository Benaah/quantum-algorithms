#!/usr/bin/env python3
"""
Shor's Factoring Algorithm Implementation
Factors large integers exponentially faster than classical algorithms using quantum computing.
"""

import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, Aer, execute
from qiskit.circuit.library import QFT
from qiskit.visualization import plot_histogram
import math
import random
from fractions import Fraction
import sys


class ClassicalMath:
    """Classical mathematical functions needed for Shor's algorithm."""
    
    @staticmethod
    def gcd(a, b):
        """Calculate the greatest common divisor using Euclidean algorithm."""
        while b:
            a, b = b, a % b
        return a
    
    @staticmethod
    def is_prime(n):
        """Check if a number is prime."""
        if n < 2:
            return False
        for i in range(2, int(math.sqrt(n)) + 1):
            if n % i == 0:
                return False
        return True
    
    @staticmethod
    def find_period_classical(a, N):
        """Find period classically (for comparison and small numbers)."""
        if math.gcd(a, N) != 1:
            return 0
        
        r = 1
        current = a % N
        while current != 1:
            current = (current * a) % N
            r += 1
        return r
    
    @staticmethod
    def continued_fraction_expansion(x, max_terms=20):
        """
        Compute continued fraction expansion of x.
        Returns list of convergents (numerator, denominator).
        """
        convergents = []
        
        # Convert to Fraction for exact arithmetic
        if isinstance(x, float):
            x = Fraction(x).limit_denominator(10000)
        
        a = x.numerator
        b = x.denominator
        
        terms = []
        while b != 0 and len(terms) < max_terms:
            q = a // b
            terms.append(q)
            a, b = b, a % b
        
        # Calculate convergents
        for i in range(1, len(terms) + 1):
            p_prev, p_curr = 0, 1
            q_prev, q_curr = 1, 0
            
            for j, term in enumerate(terms[:i]):
                p_prev, p_curr = p_curr, term * p_curr + p_prev
                q_prev, q_curr = q_curr, term * q_curr + q_prev
            
            convergents.append((p_curr, q_curr))
        
        return convergents


class ModularExponentiation:
    """Quantum modular exponentiation circuit construction."""
    
    @staticmethod
    def create_controlled_multiply_mod(circuit, a, N, control_qubit, target_qubits, ancilla_qubits):
        """
        Create controlled multiplication by a mod N.
        This is a simplified version for demonstration.
        """
        n = len(target_qubits)
        
        # Controlled multiplication by a
        for i in range(n):
            if (a >> i) & 1:
                circuit.cswap(control_qubit, target_qubits[i], ancilla_qubits[i])
        
        # Modular reduction (simplified)
        # In a full implementation, this would be more complex
        return circuit
    
    @staticmethod
    def create_modular_exponentiation_circuit(a, N, num_counting_qubits, num_work_qubits):
        """
        Create quantum circuit for modular exponentiation.
        This is a simplified implementation for educational purposes.
        """
        total_qubits = num_counting_qubits + num_work_qubits + 1  # +1 for ancilla
        circuit = QuantumCircuit(total_qubits)
        
        # Counting qubits
        counting_qubits = list(range(num_counting_qubits))
        # Work qubits for modular arithmetic
        work_qubits = list(range(num_counting_qubits, num_counting_qubits + num_work_qubits))
        # Ancilla qubit
        ancilla_qubit = num_counting_qubits + num_work_qubits
        
        # Initialize work qubits to |1⟩
        circuit.x(work_qubits[0])
        
        # Apply controlled modular exponentiation
        for i in range(num_counting_qubits):
            # Calculate a^(2^i) mod N
            a_power = pow(a, 2**i, N)
            
            # Controlled multiplication by a_power mod N
            ModularExponentiation.create_controlled_multiply_mod(
                circuit, a_power, N, counting_qubits[i], work_qubits, [ancilla_qubit]
            )
        
        return circuit


class QuantumPeriodFinding:
    """Quantum subroutine for period finding in Shor's algorithm."""
    
    def __init__(self, a, N):
        """
        Initialize period finding with parameters a and N.
        
        Args:
            a (int): Base number for period finding
            N (int): Modulus
        """
        self.a = a
        self.N = N
        self.n = math.ceil(math.log2(N))
        
        print(f"Period finding: a={a}, N={N}")
        print(f"Need {self.n} qubits to represent N")
    
    def create_period_finding_circuit(self, num_counting_qubits=None):
        """
        Create quantum circuit for period finding.
        
        Args:
            num_counting_qubits (int): Number of counting qubits. If None, uses 2*n.
            
        Returns:
            QuantumCircuit: Period finding circuit
        """
        if num_counting_qubits is None:
            num_counting_qubits = 2 * self.n
        
        total_qubits = num_counting_qubits + self.n
        circuit = QuantumCircuit(total_qubits, num_counting_qubits)
        
        # Counting qubits (first register)
        counting_qubits = list(range(num_counting_qubits))
        # Work qubits (second register)
        work_qubits = list(range(num_counting_qubits, total_qubits))
        
        # Initialize superposition on counting qubits
        circuit.h(counting_qubits)
        
        # Initialize work qubits to |1⟩
        circuit.x(work_qubits[0])
        
        # Apply controlled modular exponentiation
        # For educational purposes, we use a simplified version
        for i in range(num_counting_qubits):
            # Calculate a^(2^i) mod N
            a_power = pow(self.a, 2**i, self.N)
            
            # Apply controlled operation (simplified)
            # In practice, this would be modular multiplication
            if a_power != 1:
                # Apply controlled rotation or other operation
                # This is a placeholder for the actual modular arithmetic
                circuit.cu1(2 * math.pi * a_power / self.N, counting_qubits[i], work_qubits[0])
        
        # Apply inverse QFT to counting register
        circuit.append(QFT(num_counting_qubits, inverse=True), counting_qubits)
        
        # Measure counting qubits
        circuit.measure(counting_qubits, range(num_counting_qubits))
        
        return circuit
    
    def find_period(self, shots=2048):
        """
        Find the period using quantum period finding.
        
        Args:
            shots (int): Number of shots for quantum execution
            
        Returns:
            int: Estimated period, or None if not found
        """
        # Create and run circuit
        circuit = self.create_period_finding_circuit()
        
        backend = Aer.get_backend('qasm_simulator')
        job = execute(circuit, backend, shots=shots)
        result = job.result()
        counts = result.get_counts()
        
        # Analyze results
        print(f"\nPeriod finding results (top 10):")
        sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        
        for i, (measurement, count) in enumerate(sorted_counts[:10]):
            # Convert binary to decimal
            measured_value = int(measurement, 2)
            
            # Calculate phase
            phase = measured_value / (2 ** len(measurement))
            
            # Find rational approximation using continued fractions
            convergents = ClassicalMath.continued_fraction_expansion(phase)
            
            print(f"  {i+1}. Measurement: {measurement} ({count} counts)")
            print(f"     Phase: {phase:.6f}")
            print(f"     Convergents: {convergents[:3]}")
            
            # Try to find valid period from convergents
            for num, den in convergents[:3]:
                if den > 0 and den < self.N:
                    # Test if this is the period
                    if pow(self.a, den, self.N) == 1:
                        print(f"     Found period: {den}")
                        return den
        
        return None


class ShorsAlgorithm:
    """Complete implementation of Shor's factoring algorithm."""
    
    def __init__(self, N):
        """
        Initialize Shor's algorithm with number to factor.
        
        Args:
            N (int): Number to factor
        """
        self.N = N
        self.classical_math = ClassicalMath()
        
        print(f"Shor's Algorithm: Factoring N = {N}")
    
    def classical_preprocessing(self):
        """
        Classical preprocessing steps.
        
        Returns:
            tuple: (factors, success) where factors is list of factors and success is boolean
        """
        # Check if N is even
        if self.N % 2 == 0:
            print(f"N = {self.N} is even!")
            return [2, self.N // 2], True
        
        # Check if N is prime
        if self.classical_math.is_prime(self.N):
            print(f"N = {self.N} is prime!")
            return [self.N], True
        
        # Check if N is a perfect power
        for b in range(2, int(math.log2(self.N)) + 1):
            a = round(self.N ** (1/b))
            if a ** b == self.N:
                print(f"N = {self.N} = {a}^{b}")
                return [a] * b, True
        
        return None, False
    
    def find_factors(self, max_attempts=10):
        """
        Find factors using Shor's algorithm.
        
        Args:
            max_attempts (int): Maximum number of attempts
            
        Returns:
            list: List of factors, or None if not found
        """
        print(f"\nStarting Shor's algorithm for N = {self.N}")
        
        # Classical preprocessing
        factors, success = self.classical_preprocessing()
        if success:
            print(f"Found factors using classical methods: {factors}")
            return factors
        
        print("Proceeding with quantum period finding...")
        
        # Quantum period finding
        for attempt in range(max_attempts):
            print(f"\nAttempt {attempt + 1}/{max_attempts}")
            
            # Choose random a < N
            a = random.randint(2, self.N - 1)
            print(f"Chosen a = {a}")
            
            # Check if gcd(a, N) > 1
            gcd = self.classical_math.gcd(a, self.N)
            if gcd > 1:
                print(f"Found factor: gcd({a}, {self.N}) = {gcd}")
                other_factor = self.N // gcd
                return sorted([gcd, other_factor])
            
            # Find period using quantum algorithm
            period_finder = QuantumPeriodFinding(a, self.N)
            r = period_finder.find_period()
            
            if r is None:
                print("Failed to find period, trying again...")
                continue
            
            print(f"Found period: r = {r}")
            
            # Check if period is valid
            if r % 2 == 1:
                print("Period is odd, trying again...")
                continue
            
            # Calculate potential factors
            a_pow_r_half = pow(a, r // 2, self.N)
            if a_pow_r_half == self.N - 1:
                print("a^(r/2) ≡ -1 (mod N), trying again...")
                continue
            
            # Find factors
            factor1 = self.classical_math.gcd(a_pow_r_half - 1, self.N)
            factor2 = self.classical_math.gcd(a_pow_r_half + 1, self.N)
            
            if factor1 > 1 and factor2 > 1 and factor1 * factor2 == self.N:
                print(f"Found factors: {factor1} × {factor2} = {self.N}")
                return sorted([factor1, factor2])
            
            print(f"Invalid factors found: {factor1}, {factor2}")
        
        print(f"Failed to find factors after {max_attempts} attempts")
        return None
    
    def analyze_performance(self, test_numbers):
        """
        Analyze performance on different numbers.
        
        Args:
            test_numbers (list): List of numbers to test
        """
        results = []
        
        for N in test_numbers:
            print(f"\n{'='*50}")
            print(f"Testing N = {N}")
            print('='*50)
            
            start_time = time.time()
            factors = self.find_factors(max_attempts=5)
            end_time = time.time()
            
            if factors:
                print(f"SUCCESS: {N} = {' × '.join(map(str, factors))}")
                results.append({
                    'N': N,
                    'factors': factors,
                    'success': True,
                    'time': end_time - start_time
                })
            else:
                print(f"FAILED to factor {N}")
                results.append({
                    'N': N,
                    'factors': None,
                    'success': False,
                    'time': end_time - start_time
                })
        
        return results


def demonstrate_shors_algorithm():
    """
    Demonstrate Shor's factoring algorithm with various examples.
    """
    print("Shor's Factoring Algorithm Demonstration")
    print("=" * 50)
    
    # Test with small numbers
    test_numbers = [15, 21, 35, 77, 143]
    
    print("Testing with small numbers for demonstration:")
    print("Note: This is an educational implementation with simplified quantum circuits")
    print("Full implementation would require more sophisticated modular arithmetic circuits")
    
    for N in test_numbers:
        print(f"\n{'='*60}")
        print(f"Factoring N = {N}")
        print('='*60)
        
        shor = ShorsAlgorithm(N)
        factors = shor.find_factors(max_attempts=3)
        
        if factors:
            print(f"✓ SUCCESS: {N} = {' × '.join(map(str, factors))}")
        else:
            print(f"✗ FAILED to factor {N}")
    
    # Compare with classical period finding
    print(f"\n{'='*60}")
    print("Comparing quantum and classical period finding")
    print('='*60)
    
    for a, N in [(7, 15), (2, 21), (3, 35)]:
        print(f"\nFinding period of a={a} mod N={N}")
        
        # Classical
        classical_period = ClassicalMath.find_period_classical(a, N)
        print(f"Classical period: {classical_period}")
        
        # Quantum (simplified)
        period_finder = QuantumPeriodFinding(a, N)
        quantum_period = period_finder.find_period(shots=1024)
        print(f"Quantum period: {quantum_period}")


if __name__ == "__main__":
    import time
    demonstrate_shors_algorithm()