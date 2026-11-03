import numpy as np
from .als import ImplicitALS

class TimeTargetALS(ImplicitALS):

    def _update_factors(self, R, fixed_factors):
        n_rows = R.shape[0]
        k = self.factors

        gram = fixed_factors.T @ fixed_factors
        eye = np.eye(k)

        updated = np.zeros(
            (n_rows, k),
            dtype=np.float64
        )

        for row in range(n_rows):
            start = R.indptr[row]
            end = R.indptr[row + 1]

            indices = R.indices[start:end]
            targets = R.data[start:end]

            if len(indices) == 0:
                continue

            Y = fixed_factors[indices]

            A = (
                gram
                + self.alpha * (Y.T @ Y)
                + self.regularization * eye
            )

            b = (1.0 + self.alpha) * (
                Y.T @ targets
            )

            updated[row] = np.linalg.solve(A, b)

        return updated
