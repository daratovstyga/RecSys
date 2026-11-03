import numpy as np
import time

class ImplicitALS:
    def __init__(
        self,
        factors=32,
        regularization=0.1,
        alpha=20.0,
        iterations=10,
        random_state=42
    ):
        self.factors = factors
        self.regularization = regularization
        self.alpha = alpha
        self.iterations = iterations
        self.random_state = random_state

    def _update_factors(self, R, fixed_factors):
        n_rows = R.shape[0]
        k = self.factors

        gram = fixed_factors.T @ fixed_factors
        eye = np.eye(k)

        updated = np.zeros((n_rows, k), dtype=np.float64)

        for row in range(n_rows):
            start = R.indptr[row]
            end = R.indptr[row + 1]

            indices = R.indices[start:end]
            values = R.data[start:end]

            if len(indices) == 0:
                continue

            Y = fixed_factors[indices]
            confidence_extra = self.alpha * values

            A = (
                gram
                + (Y.T * confidence_extra) @ Y
                + self.regularization * eye
            )

            b = Y.T @ (1.0 + confidence_extra)

            updated[row] = np.linalg.solve(A, b)

        return updated

    def fit(self, R):
        R = R.tocsr().astype(np.float64)
        R.sort_indices()

        rng = np.random.default_rng(self.random_state)

        n_users, n_items = R.shape

        self.user_factors = rng.normal(
            0, 0.01, (n_users, self.factors)
        )

        self.item_factors = rng.normal(
            0, 0.01, (n_items, self.factors)
        )

        Rt = R.T.tocsr()
        Rt.sort_indices()

        for iteration in range(self.iterations):
            start = time.time()

            self.user_factors = self._update_factors(
                R, self.item_factors
            )

            self.item_factors = self._update_factors(
                Rt, self.user_factors
            )

            print(
                f"Iteration {iteration + 1}/{self.iterations}: "
                f"{time.time() - start:.1f} sec"
            )

        return self

    def predict(self, user_idx):
        return (
            self.user_factors[user_idx]
            @ self.item_factors.T
        )
