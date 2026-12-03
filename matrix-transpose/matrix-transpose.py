import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    matrix = np.array(A)
    rows, columns = matrix.shape
    A_transposed = np.zeros((columns, rows), dtype=matrix.dtype)
    
    for i in range(rows):
        for j in range(columns):
            A_transposed[j, i] = matrix[i, j]
            
    return A_transposed