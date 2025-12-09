# Quantum Algorithms Projects

This directory contains implementations of fundamental quantum algorithms that demonstrate quantum computational advantages.

## Projects

### 1. Grover's Search Algorithm (`grovers_search.py`)
**Difficulty**: Intermediate  
**Description**: Searches for marked items in an unstructured database with quadratic speedup over classical algorithms.

**Key Features**:
- Implements the oracle that marks target states
- Creates diffusion operator for amplitude amplification
- Optimizes iteration count for maximum success probability
- Visualizes results and analyzes performance
- Demonstrates quantum advantage in search problems

**Usage**:
```python
from grovers_search import GroversSearch

# Search for item 5 in 4-qubit system
grover = GroversSearch(num_qubits=4, marked_items=[5])
counts = grover.run_search(shots=2048)
grover.analyze_results(counts)
grover.visualize_results(counts)
```

**Mathematical Background**:
- Uses amplitude amplification to increase probability of marked states
- Optimal iterations: ⌊π/4 × √(N/M)⌋ where N=total states, M=marked states
- Achieves O(√N) complexity vs O(N) for classical search

### 2. Shor's Factoring Algorithm (Coming Soon)
**Difficulty**: Intermediate  
**Description**: Factors large integers exponentially faster than classical algorithms using quantum Fourier transform.

**Planned Features**:
- Quantum period finding subroutine
- Classical pre/post-processing
- Modular exponentiation circuit
- QFT implementation
- Complete factoring workflow

## Requirements

- Qiskit >= 0.45.0
- NumPy >= 1.24.0
- Matplotlib >= 3.7.0

## Running the Projects

Each project can be run independently:

```bash
# Run Grover's search demonstration
python grovers_search.py

# Run specific examples
python -c "from grovers_search import demonstrate_grovers_search; demonstrate_grovers_search()"
```

## Learning Objectives

1. **Understand quantum algorithm design patterns**
2. **Implement quantum oracles and operators**
3. **Analyze quantum algorithm complexity**
4. **Visualize quantum state evolution**
5. **Compare quantum vs classical performance**

## Next Steps

After mastering these algorithms:
1. Try implementing custom oracles for specific problems
2. Experiment with different numbers of qubits
3. Compare theoretical vs actual performance
4. Implement hybrid classical-quantum algorithms
5. Explore recent algorithmic improvements and optimizations

## References

- [Grover's Algorithm - Qiskit Textbook](https://qiskit.org/textbook/ch-algorithms/grover.html)
- [Shor's Algorithm - Qiskit Textbook](https://qiskit.org/textbook/ch-algorithms/shor.html)
- [Quantum Algorithm Zoo](https://quantumalgorithmzoo.org/)
- [Original Grover Paper (1996)](https://arxiv.org/abs/quant-ph/9605043)