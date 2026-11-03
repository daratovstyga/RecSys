import numpy as np
from scipy import sparse

class ItemBasedCF:
    def __init__(self, top_neighbors=50):
        self.top_neighbors = top_neighbors

    def fit(self, X):
        self.X = X.tocsr().astype(np.float32)

        counts = np.asarray(
            self.X.power(2).sum(axis=0)
        ).ravel()

        norms = np.sqrt(counts)
        norms[norms == 0] = 1.0

        similarity = (
            self.X.T @ self.X
        ).toarray()

        similarity /= norms[:, None]
        similarity /= norms[None, :]

        np.fill_diagonal(similarity, 0.0)

        if self.top_neighbors < similarity.shape[1]:
            for i in range(similarity.shape[0]):
                row = similarity[i]
                remove = np.argpartition(
                    row, -self.top_neighbors
                )[:-self.top_neighbors]
                row[remove] = 0.0

        self.similarity = sparse.csr_matrix(similarity)

        return self

    def predict(self, user_idx):
        user_history = self.X[user_idx]

        scores = user_history @ self.similarity

        return np.asarray(scores.toarray()).ravel()
